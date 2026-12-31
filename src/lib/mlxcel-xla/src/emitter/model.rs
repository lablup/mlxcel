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

//! Emits the `decode_step` / `prefill` StableHLO modules for the supported dense
//! architectures from Rust. One per-layer core ([`emit_transformer_layer`], built
//! on the shared [`emit_attention`] of issue #494) serves every family: the norm
//! placement, q/k norm, sliding windows, and dual RoPE of issue #497, and the
//! LayerNorm / parallel block / interleaved-and-partial RoPE / dense MLP / scalar
//! multipliers of issue #498, are flags on that one path. Llama / Qwen2 / Gemma2
//! emit byte-for-byte the op sequence the graphs carried before.
//!
//! Signature mirrors spike/openxla/model_jax.py `decode_step`:
//!   main(params..., token, pos, cache_len, kcache, vcache)
//!       -> (logits[V], kcache, vcache)
//! Weights are individual tensor inputs in the same order JAX emitted
//! (alphabetical within each layer), each carrying its pytree-path loc so the
//! arg-to-weight mapping is self-documenting and reuses the JAX weight glue. For
//! a `qkv_bias` architecture (Qwen2) the per-layer q/k/v projection biases follow
//! the layer's weights (see [`take_layer_weights`]). For an untied checkpoint
//! (`tie_word_embeddings = false`) a separate `params['lm_head']` weight follows
//! `final_norm` and feeds the final logits projection in place of the shared
//! `embed` matrix (see [`take_lm_head`]); a tied checkpoint emits no such arg and
//! is byte-identical to before.

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};

use super::builder::{Builder, Precision, ProjectionLayout, Ty, Val, precision_from_env};
use super::config::{
    BcdtNorm, Config, DeepStackConfig, MoeScoring, MropeLayout, NormStyle, SsmConfig, SsmKind,
    WeightScheme,
};
use super::delta::{self, DeltaConfig};
use super::delta_model;
use super::layer_attn::{AttnWindow, LayerAttn, RopeTableId};
use super::layer_loop::LayerVisit;
use super::moe::{self, MoeBiasW, MoeDispatch, MoeLayerW, MoeSharedW, StoredWeight};
use super::moe_packed::{ExpertSlot, PackedFormat, PackedParts, PackedProj};
use super::prefill_plan::PrefillEntry;
use super::rope;
use super::ssm::{self, BcdtNormW, Mamba1MixerW, Mamba2MixerW, SsmLayerState, SsmMixerW};
use super::ssm_rwkv7::Rwkv7MixerW;
use super::ssm_scan::SsmPrefillForm;

#[path = "model_plamo2.rs"]
mod plamo2;
#[path = "model_prefill_chunk.rs"]
mod prefill_chunk;
#[path = "model_recurrent.rs"]
mod recurrent;
#[path = "model_rwkv7.rs"]
mod rwkv7;
use prefill_chunk::PrefillPast;
use recurrent::RecurrentLayers;
#[path = "kimi_linear_emit.rs"]
mod kimi;
#[path = "model_kv_share.rs"]
mod kv_share;
#[path = "model_mla.rs"]
mod mla;
#[path = "model_ple.rs"]
mod ple_core;

/// Canonical finite additive-attention value for a disallowed prefill edge.
///
/// The embeddings entry accepts only `0.0` (allowed) and this value (masked).
/// Negative infinity is deliberately rejected so every caller, compiler target,
/// and softmax lowering observes the same finite input convention as the existing
/// token prefill graph.
pub(crate) const PREFILL_EMBEDDINGS_MASKED_VALUE: f32 = -1e30;

/// Runtime tensor element types understood by the prefill-embeddings schema
/// validator. The graph currently consumes f32 hidden states and an f32 additive
/// bias; the other variants exist so callers get an actionable error before IREE
/// compilation/invocation instead of silently reinterpreting bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillEmbeddingsDType {
    F32,
    F16,
    Bf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PositionInputMode {
    OneD,
    Mrope3D,
}

/// Shape/dtype metadata validated before compiling or invoking
/// `prefill_embeddings.main`.
///
/// Argument order after the model weights is stable and deliberately documented
/// here: `embeddings`, `positions`, `real_len`, `attention_bias`. The explicit
/// `position_mode` fixes positions as either `[L]` or M-RoPE `[3,L]`; rank is
/// never inferred from the payload after the runtime boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillEmbeddingsInputMetadata {
    pub embeddings_shape: [usize; 2],
    pub embeddings_dtype: PrefillEmbeddingsDType,
    pub position_mode: PositionInputMode,
    /// The first `positions_rank` dimensions are significant.
    pub positions_shape: [usize; 2],
    pub positions_rank: usize,
    pub attention_bias_shape: [usize; 2],
    pub attention_bias_dtype: PrefillEmbeddingsDType,
    pub real_len: usize,
}

impl PrefillEmbeddingsInputMetadata {
    /// Metadata for the static context-capacity schema emitted for `c`.
    pub(crate) fn canonical(c: &Config) -> Self {
        let lp = c.context_capacity;
        Self {
            embeddings_shape: [lp, c.hidden],
            embeddings_dtype: PrefillEmbeddingsDType::F32,
            position_mode: if c.uses_mrope() {
                PositionInputMode::Mrope3D
            } else {
                PositionInputMode::OneD
            },
            positions_shape: if c.uses_mrope() { [3, lp] } else { [lp, 0] },
            positions_rank: if c.uses_mrope() { 2 } else { 1 },
            attention_bias_shape: [lp, lp],
            attention_bias_dtype: PrefillEmbeddingsDType::F32,
            real_len: lp,
        }
    }
}

/// Validate the static prefill-from-embeddings input contract before compiling or
/// invoking the graph.
///
/// `real_len` selects the output row but does not alter padded-row computation:
/// callers provide a complete `[Lp, Lp]` bias for the whole static bucket. For
/// token-parity padding, padded rows therefore retain the same causal pattern as
/// ordinary rows, while real rows mask every future/padded key.
pub(crate) fn validate_prefill_embeddings_metadata(
    c: &Config,
    metadata: &PrefillEmbeddingsInputMetadata,
) -> Result<(), String> {
    let lp = c.context_capacity;
    let want_embeddings = [lp, c.hidden];
    if metadata.embeddings_shape != want_embeddings {
        return Err(format!(
            "prefill embeddings shape {:?} does not match required {:?}",
            metadata.embeddings_shape, want_embeddings
        ));
    }
    if metadata.embeddings_dtype != PrefillEmbeddingsDType::F32 {
        return Err(format!(
            "prefill embeddings dtype {:?} is unsupported; expected F32",
            metadata.embeddings_dtype
        ));
    }
    let expected_position_mode = if c.uses_mrope() {
        PositionInputMode::Mrope3D
    } else {
        PositionInputMode::OneD
    };
    let expected_positions_shape = if c.uses_mrope() { [3, lp] } else { [lp, 0] };
    let expected_positions_rank = if c.uses_mrope() { 2 } else { 1 };
    if metadata.position_mode != expected_position_mode
        || metadata.positions_shape != expected_positions_shape
        || metadata.positions_rank != expected_positions_rank
    {
        return Err(format!(
            "prefill position mode/shape {:?} {:?} rank {} does not match required {:?} {:?} rank {}",
            metadata.position_mode,
            metadata.positions_shape,
            metadata.positions_rank,
            expected_position_mode,
            expected_positions_shape,
            expected_positions_rank,
        ));
    }
    if metadata.attention_bias_shape != [lp, lp] {
        return Err(format!(
            "prefill attention-bias shape {:?} does not match required [{}, {}]",
            metadata.attention_bias_shape, lp, lp
        ));
    }
    if metadata.attention_bias_dtype != PrefillEmbeddingsDType::F32 {
        return Err(format!(
            "prefill attention-bias dtype {:?} is unsupported; expected F32",
            metadata.attention_bias_dtype
        ));
    }
    if !(1..=lp).contains(&metadata.real_len) {
        return Err(format!(
            "prefill real_len {} is outside the required range 1..={lp}",
            metadata.real_len,
        ));
    }
    Ok(())
}

/// Validate a canonical additive attention-bias payload. Generic families use
/// [`PREFILL_EMBEDDINGS_MASKED_VALUE`]; Gemma3's authoritative VLM mask uses
/// `f32::MIN`. NaN, infinity, and intermediate values are rejected.
pub(crate) fn validate_prefill_embeddings_attention_bias(
    c: &Config,
    bias: &[f32],
) -> Result<(), String> {
    let expected = c
        .context_capacity
        .checked_mul(c.context_capacity)
        .ok_or_else(|| {
            format!(
                "prefill attention-bias size overflows for context capacity {}",
                c.context_capacity
            )
        })?;
    if bias.len() != expected {
        return Err(format!(
            "prefill attention bias has {} elements; expected {expected}",
            bias.len()
        ));
    }
    let masked_value = if c.embeddings_prefill_uses_authoritative_mask {
        f32::MIN
    } else {
        PREFILL_EMBEDDINGS_MASKED_VALUE
    };
    if let Some((index, value)) = bias
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| *value != 0.0 && *value != masked_value)
    {
        return Err(format!(
            "prefill attention bias at flat index {index} is {value}; expected only 0 or {}",
            masked_value
        ));
    }
    Ok(())
}
/// Per-layer weight handles (JAX alphabetical order: down, gate, in_ln,
/// post_ln, up, wk, wo, wq, wv). `bk`/`bq`/`bv` are the q/k/v projection biases,
/// present only for an architecture with `qkv_bias` (Qwen2); `None` for Llama,
/// where the bias add emits no op so the graph is byte-identical to before.
///
/// The dense arch pack (issue #498) adds three optionalities: `gate` is `None`
/// for a dense (non-gated) MLP (StarCoder2, which has only `up`=c_fc and
/// `down`=c_proj); `post_ln` is `None` for a parallel-block arch (Cohere/Cohere2,
/// which has no `post_attention_layernorm`); and the `*_bias` handles carry the
/// LayerNorm affine biases (`in_ln_bias`/`post_ln_bias`, StableLM/StarCoder2), the
/// output-projection bias (`wo_bias`, StarCoder2), and the MLP biases
/// (`down_bias`/`gate_bias`/`up_bias`, StarCoder2). All are `None` for the Llama
/// family, so its graphs are byte-identical.
struct LayerW {
    /// MLP down projection. `None` on a MoE layer (issue #500), whose FFN uses `moe`
    /// instead; `Some` for every dense layer (all non-MoE models, and the leading
    /// dense layers of a MoE model), so the dense-MLP op sequence is unchanged.
    down: Option<Val>,
    gate: Option<Val>,
    /// `input_layernorm` (`None` for OLMo2/3, whose reordered post-norm has no
    /// input norm; the attention projects the raw residual instead).
    in_ln: Option<Val>,
    /// `post_attention_layernorm` (`None` for a parallel-block arch, which has no
    /// post-attention norm; Plain uses it as the pre-MLP norm, Gemma2/3 and OLMo2/3
    /// as the post-attn norm).
    post_ln: Option<Val>,
    /// MLP up projection. `None` on a MoE layer (issue #500); `Some` for every dense
    /// layer, so the dense-MLP op sequence is unchanged.
    up: Option<Val>,
    wk: Option<Val>,
    wo: Option<Val>,
    wq: Option<Val>,
    wv: Option<Val>,
    /// The MLA projections (issue #4197). Mutually exclusive with the
    /// ordinary q/k/v projection handles above.
    mla: Option<MlaLayerW>,
    bk: Option<Val>,
    bq: Option<Val>,
    bv: Option<Val>,
    /// q/k norm weights (`None` unless the arch has `qk_norm`). Per-head families
    /// (Qwen3 / Gemma3) size them `[head_dim]`; flat families (OLMo2/3) size them
    /// `[n_q*head_dim]` / `[n_kv*head_dim]`.
    q_norm: Option<Val>,
    k_norm: Option<Val>,
    /// Gemma2/3 pre/post feed-forward norms and the OLMo2/3 post-feedforward norm
    /// (`None` for the plain families). Gemma2/3 wrap each sublayer: `post_ln` is
    /// the POST-attn norm, `pre_ff_ln` the pre-MLP norm, `post_ff_ln` the post-MLP
    /// norm. OLMo2/3 have `post_ln` (post-attn) and `post_ff_ln` (post-MLP) only.
    pre_ff_ln: Option<Val>,
    post_ff_ln: Option<Val>,
    /// #498 LayerNorm affine biases (`in_ln_bias`/`post_ln_bias`, StableLM /
    /// StarCoder2), the o_proj bias (`wo_bias`, StarCoder2), and the MLP biases
    /// (`down_bias`/`gate_bias`/`up_bias`, StarCoder2). `None` for every arch that
    /// carries no such bias, so the Llama family is byte-identical.
    in_ln_bias: Option<Val>,
    post_ln_bias: Option<Val>,
    wo_bias: Option<Val>,
    /// Per-head attention sink logits `[n_q]` (gpt-oss, issue #4198); `None`
    /// for every family without `Config::attn_sinks`.
    sinks: Option<Val>,
    down_bias: Option<Val>,
    gate_bias: Option<Val>,
    up_bias: Option<Val>,
    /// MoE FFN weight handles (issue #500), `Some` on a MoE layer (router, stacked
    /// experts, optional shared expert); `None` on a dense layer.
    moe: Option<MoeLayerW>,
    /// Phi4MM's immutable speech/vision adapter pairs. The request's numeric
    /// mode gates their deltas per row; the base weights are never mutated.
    phi4_lora: Option<Phi4LayerLoraW>,
    /// The SSM mixer of a recurrent layer; `None` on every attention layer. A
    /// recurrent layer sets only this and `in_ln`.
    ssm: Option<SsmMixerW>,
    /// The RWKV7 time mix and channel mix (issue #3355); `None` on every other
    /// layer. An RWKV7 layer sets only this plus `in_ln` / `post_ln`.
    rwkv7: Option<Rwkv7MixerW>,
    /// The GatedDeltaNet mixer of a Qwen3-Next / Qwen3.5 delta layer; `None` on
    /// every other layer (issue #3353).
    delta: Option<super::delta_model::DeltaMixerW>,
    /// The KDA mixer of a Kimi-Linear linear layer (issue #3354). A layer sets at
    /// most one of `delta` / `kda`, matching its `MixerKind`.
    kda: Option<kimi::KdaMixerW>,
    /// The `[1]` scalar a `layer_scalar` arch (Gemma 4, #4199) multiplies the
    /// layer output by; `None` for every other family.
    layer_scalar: Option<Val>,
    /// The per-layer input embedding gate (Gemma 4 E2B / E4B, #4234); `None`
    /// for every config without `Config::per_layer_input`.
    ple: Option<ple_core::PleLayerW>,
}

struct MlaLayerW {
    /// The small q-lora pair (`q_lora_rank = Some`); `None` for a direct q
    /// projection (DeepSeek-V2-Lite, Kimi-Linear, `q_lora_rank = None`).
    q_a: Option<Val>,
    q_a_norm: Option<Val>,
    q_b: Option<Val>,
    /// Direct `[n_q*q_head_dim, hidden]` query projection (`q_lora_rank = None`).
    q: Option<Val>,
    kv_a: Val,
    kv_a_norm: Val,
    /// Fused latent-to-key/value expansion (`KvLayout::Fused`); `None` when
    /// the checkpoint ships the per-head pair below instead.
    kv_b: Option<Val>,
    /// Per-head latent-to-key expansion `[n_q, kv_lora_rank, qk_nope]`.
    embed_q: Option<Val>,
    /// Per-head latent-to-value expansion `[n_q, v_head, kv_lora_rank]`.
    unembed_out: Option<Val>,
    o: Val,
}

#[derive(Clone)]
struct LoraPairW {
    a: Val,
    b: Val,
    scale: f32,
}

#[derive(Clone)]
struct ModalLoraW {
    speech: LoraPairW,
    vision: LoraPairW,
}

struct Phi4LayerLoraW {
    qkv: ModalLoraW,
    o: ModalLoraW,
    gate_up: ModalLoraW,
    down: ModalLoraW,
}

impl LayerW {
    /// The dense MLP weight `w`, present on every dense layer. Panics only if a MoE
    /// layer reaches a dense-MLP emit path, which the `is_moe_layer` branch guards
    /// against, so the dense paths are never taken for a MoE layer.
    fn dense(w: &Option<Val>) -> &Val {
        w.as_ref()
            .expect("dense MLP weight taken on a dense layer (MoE layers use `moe`)")
    }
}

struct Args {
    embed: Val,
    /// `None` for a norm without a weight (`Config::norm_weightless`).
    final_norm: Option<Val>,
    /// Final-norm affine bias (`Some` for a LayerNorm arch, #498).
    final_norm_bias: Option<Val>,
    /// Untied LM head (`None` when tied; the tail then reuses `embed`).
    lm_head: Option<Val>,
    /// The model-level per-layer input embedding weights (#4234).
    ple: Option<ple_core::PleModelW>,
    layers: Vec<LayerW>,
    adapter_mode: Option<Val>,
    token: Val,
    pos: Val,
    cache_len: Val,
    kcache: Val,
    vcache: Val,
}

/// One (arg index, type, pytree-path loc) entry used to render the signature.
pub(super) struct ArgDecl {
    ty: Ty,
    loc: String,
    /// Issue #3060: render this argument as an ABI-level scalar (`i32`) instead
    /// of a rank-0 `tensor<i32>` buffer view. A rank-0 tensor argument can only
    /// reach host-side slice offsets and mask bounds through a host-visible
    /// staging resource, so IREE materialized a 192-byte
    /// `!stream.resource<staging>` alloca and three `stream.resource.load`s per
    /// single-sequence decode step. Passing the value itself in the VM call
    /// removes that staging entirely. Only the single-sequence decode marks its
    /// token/pos/cache_len args; every other graph keeps tensor arguments.
    abi_scalar: bool,
}

/// Append one (type, pytree-path loc) arg, returning a handle to it. `idx` is the
/// running arg counter; sharing it across every graph kind keeps arg numbering
/// identical to the hand-written builders this replaced.
pub(super) fn take_arg(decls: &mut Vec<ArgDecl>, idx: &mut usize, ty: Ty, loc: String) -> Val {
    let val = Builder::arg(*idx, ty.clone());
    decls.push(ArgDecl {
        ty,
        loc,
        abi_scalar: false,
    });
    *idx += 1;
    val
}

/// Append one ABI-level `i32` scalar argument (issue #3060) and return the
/// rank-0 `tensor<i32>` handle the body consumes. The signature renders the
/// bare `i32`, but the StableHLO ops that take an index or a broadcast operand
/// still want a tensor, so the prologue rebuilds one with
/// `tensor.from_elements`. That rebuild does not reintroduce the staging
/// resource: the value already arrives on the host-side VM argument list, which
/// is the whole point of the ABI change. Mirroring the tensor for every
/// downstream use keeps the op sequence after the prologue byte-identical to the
/// buffer-argument graph.
fn take_abi_scalar_arg(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    loc: String,
) -> Val {
    let ty = Ty::scalar("i32");
    let arg = Builder::arg(*idx, ty.clone());
    decls.push(ArgDecl {
        ty,
        loc,
        abi_scalar: true,
    });
    *idx += 1;
    b.tensor_from_elements_i32(&arg)
}

/// Take one linear-projection weight `[out, in_]`, returning an `[out, in_]` f32
/// handle the forward consumes uniformly. For an unquantized checkpoint (or with
/// the packed path off) this is a single f32 arg, byte-identical to before. For an
/// MLX affine-quantized checkpoint with `MLXCEL_XLA_QUANT=packed` (issue #516) it is
/// THREE args, the packed `[out, in_/(32/bits)]` `ui32` weight and its
/// `[out, in_/group_size]` `scales` / `biases` (in the checkpoint's own dtype,
/// `Config::quant_scale_dtype`, issue #603), reconstructed to the `[out, in_]`
/// f32 weight IN THE GRAPH via [`Builder::dequant_affine`]. That reconstruction is
/// bit-identical to the host `dequantize_affine`, so the downstream forward (and its
/// optional f16 contraction demotion) is unchanged and stays token-exact. The three
/// args are declared packed, scales, biases, the order [`weight_specs`]
/// (`weights.rs`) mirrors so the loader's uploaded buffers line up with the graph.
pub(super) fn take_weight(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    out: usize,
    in_: usize,
    loc: String,
) -> Val {
    match &c.quantization {
        Some(qc) if c.packed_args && c.supports_packed_quant() => {
            let in_packed = in_ * qc.bits / 32;
            let n_groups = in_ / qc.group_size;
            // issue #2889: the native GEMV dispatch carries the packed weight as a
            // signless `i32` operand. The StableHLO input pipeline legalizes
            // unsigned integers away, and a `flow.dispatch` operand with a `ui32`
            // type has no legalization (the pass rejects it outright), so the
            // native path uses the same-width signless type. The kernel reads
            // the buffer as `uint32_t`, so the bits are unchanged.
            let packed_elt = if b.native_proj_enabled() {
                "i32"
            } else {
                "ui32"
            };
            let packed = take_arg(
                decls,
                idx,
                Ty::new(vec![out, in_packed], packed_elt),
                loc.clone(),
            );
            let scales = take_arg(
                decls,
                idx,
                Ty::new(vec![out, n_groups], c.quant_scale_dtype.elt()),
                format!("{loc}.scales"),
            );
            let biases = take_arg(
                decls,
                idx,
                Ty::new(vec![out, n_groups], c.quant_scale_dtype.elt()),
                format!("{loc}.biases"),
            );
            if b.native_proj_enabled() {
                // issue #2889 / #2922: leave the weight packed and let the native
                // HIP GEMV consume the three tensors; the returned handle only
                // names the packed argument for the linear helpers to find. Both
                // layouts are native now: `InOut` (single decode) dispatches the
                // rank-1 kernel and `OutIn` (ragged batch) the multi-row one, so
                // the logical shape follows the graph's layout.
                let logical = Val {
                    name: packed.name.clone(),
                    ty: Ty::f32(match b.projection_layout() {
                        ProjectionLayout::OutIn => vec![out, in_],
                        ProjectionLayout::InOut => vec![in_, out],
                    }),
                };
                b.register_packed_operand(
                    &logical,
                    super::builder::PackedOperand {
                        packed: packed.clone(),
                        scales: scales.clone(),
                        biases: biases.clone(),
                        out,
                        input: in_,
                    },
                );
                return logical;
            }
            // The packed dequant always reconstructs the checkpoint's `[out, in]`.
            // The `InOut` graphs consume the transposed form, which costs one
            // in-graph transpose per weight (the packed opt-in already trades
            // decode throughput for upload bytes, so it keeps working).
            let w = b.dequant_affine(&packed, &scales, &biases, qc.bits, qc.group_size);
            match b.projection_layout() {
                ProjectionLayout::OutIn => w,
                ProjectionLayout::InOut => b.transpose(&w, &[1, 0]),
            }
        }
        // issue #572: on the f16 GPU path, declare the resident projection weight as
        // an f16 arg (uploaded f16-resident by the loader) instead of an f32 arg the
        // dot demotes in-graph. `dot_general` sees the same f16 operand either way
        // (its f32->f16 convert is skipped for an already-f16 weight), so this stays
        // token-exact while halving the weight's per-step DRAM read. f32 / bf16
        // precision and the fused layouts keep the f32 arg (byte-identical goldens).
        _ => {
            let elt = projection_elt(b, c);
            // issue #2859: in the `InOut` layout the loader transposes the
            // checkpoint's `[out, in]` projection once at upload, so the dense
            // forward can contract the shared axis instead of transposing every
            // decode step. The `OutIn` graphs keep the checkpoint layout.
            let shape = match b.projection_layout() {
                ProjectionLayout::OutIn => vec![out, in_],
                ProjectionLayout::InOut => vec![in_, out],
            };
            take_arg(decls, idx, Ty::new(shape, elt), loc)
        }
    }
}

/// Element type of a projection weight argument: f16 on the f16 GPU path, whose
/// loader uploads the weight f16-resident (issue #572), else f32. Shared by the
/// dense projection args and the single-sequence head operand (issue #2863) so
/// the two cannot drift from the loader's `resident_f16` decision.
fn projection_elt(b: &Builder, c: &Config) -> &'static str {
    if b.precision() == Precision::F16 && c.supports_f16_resident() {
        "f16"
    } else {
        "f32"
    }
}

/// Take the final logits operand for the layout this graph declares. Called
/// right after `final_norm` and before the layers, so the weight arg order is
/// embed, final_norm, [lm_head or head operand], layers..., matching
/// `weight_names` in `iree.rs`.
///
/// In [`ProjectionLayout::OutIn`] (the ragged batch engine) this is the untied
/// `params['lm_head']` (`[V, H]`), or `None` for a tied checkpoint that reuses
/// `embed`; that path stays byte-identical. In [`ProjectionLayout::InOut`] (the
/// single-sequence graphs, issue #2863) the head always gets its own `[H, V]`
/// operand that the loader uploads transposed once, so the per-step
/// `dot_general` contracts the hidden axis and IREE stops materializing a
/// full-weight transpose fused with the f32 -> f16 convert on every decode step.
/// A tied checkpoint keeps its `[V, H]` embed arg for the gather and adds this
/// second arg, which the loader reads from the same tensor.
///
/// When the checkpoint stores the head 4-bit and native mode is on (issue
/// #2891), the `InOut` head instead takes the packed `[V, H/8]` weight plus its
/// f16 scales/biases, exactly like a projection: the decode graph leaves them to
/// the native GEMV, and prefill (which does not run the dispatch) dequantizes
/// and transposes them in the graph so both still share one weight list.
fn take_lm_head(
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    b: &mut Builder,
) -> Option<Val> {
    match b.projection_layout() {
        ProjectionLayout::InOut => {
            let loc = if c.tie_word_embeddings {
                "params['embed']"
            } else {
                "params['lm_head']"
            };
            if c.native_head {
                let qc = c
                    .quantization
                    .as_ref()
                    .expect("a packed LM head needs the checkpoint quantization");
                let in_packed = c.hidden * qc.bits / 32;
                let n_groups = c.hidden / qc.group_size;
                let packed_elt = if b.native_proj_enabled() {
                    "i32"
                } else {
                    "ui32"
                };
                let packed = take_arg(
                    decls,
                    idx,
                    Ty::new(vec![c.vocab, in_packed], packed_elt),
                    loc.into(),
                );
                let scales = take_arg(
                    decls,
                    idx,
                    Ty::new(vec![c.vocab, n_groups], c.quant_scale_dtype.elt()),
                    format!("{loc}.scales"),
                );
                let biases = take_arg(
                    decls,
                    idx,
                    Ty::new(vec![c.vocab, n_groups], c.quant_scale_dtype.elt()),
                    format!("{loc}.biases"),
                );
                // Prefill keeps a loader-dequantized `[H, V]` operand: the head
                // is a sequence contraction there, and reconstructing it in the
                // graph would materialize the whole vocabulary matrix on every
                // request. Both forms are in the shared weight list so every
                // graph kind keeps the same argument positions.
                let head = take_arg(
                    decls,
                    idx,
                    Ty::new(vec![c.hidden, c.vocab], projection_elt(b, c)),
                    format!("{loc}.f16"),
                );
                if b.native_proj_enabled() {
                    let logical = Val {
                        name: packed.name.clone(),
                        ty: Ty::f32(vec![c.hidden, c.vocab]),
                    };
                    b.register_packed_operand(
                        &logical,
                        super::builder::PackedOperand {
                            packed: packed.clone(),
                            scales: scales.clone(),
                            biases: biases.clone(),
                            out: c.vocab,
                            input: c.hidden,
                        },
                    );
                    Some(logical)
                } else {
                    Some(head)
                }
            } else {
                let elt = projection_elt(b, c);
                Some(take_arg(
                    decls,
                    idx,
                    Ty::new(vec![c.hidden, c.vocab], elt),
                    loc.into(),
                ))
            }
        }
        ProjectionLayout::OutIn => {
            if c.tie_word_embeddings {
                None
            } else {
                Some(take_arg(
                    decls,
                    idx,
                    Ty::f32(vec![c.vocab, c.hidden]),
                    "params['lm_head']".into(),
                ))
            }
        }
    }
}

/// The weight the final logits projection multiplies by: the dedicated `lm_head`
/// for an untied checkpoint, else the tied token-embedding matrix. Both are
/// `[V, H]` (`linear` computes `x @ W^T`), so the tail is identical apart from
/// which buffer it reads. In [`ProjectionLayout::InOut`] the taken head is
/// always `Some` (the transposed `[H, V]` operand), so the `embed` fallback only
/// serves the batch engine.
fn head_weight<'a>(embed: &'a Val, lm_head: &'a Option<Val>) -> &'a Val {
    lm_head.as_ref().unwrap_or(embed)
}

/// Take a block or final norm weight (`[hidden]`). A non-parametric LayerNorm
/// (`Config::norm_weightless`, OLMo, #4194) has no such tensor, so no argument is
/// declared and the norm has no scale to multiply by; `weights::weight_specs`
/// skips the same tensors.
fn take_norm_weight(
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    loc: String,
) -> Option<Val> {
    (!c.norm_weightless).then(|| take_arg(decls, idx, Ty::f32(vec![c.hidden]), loc))
}

/// Take the final-norm affine bias `params['final_norm_bias']` (`[H]`) for a
/// LayerNorm arch (`norm_bias`, StableLM/StarCoder2), or `None` for an RMSNorm
/// arch (which emits no such arg, keeping its graph byte-identical). Taken right
/// after `final_norm` and before `lm_head`, matching `weight_specs` in
/// `weights.rs` (invoked from `iree.rs`).
fn take_final_norm_bias(decls: &mut Vec<ArgDecl>, idx: &mut usize, c: &Config) -> Option<Val> {
    if c.norm_bias {
        Some(take_arg(
            decls,
            idx,
            Ty::f32(vec![c.hidden]),
            "params['final_norm_bias']".into(),
        ))
    } else {
        None
    }
}

/// Append layer `li`'s weights in the one canonical order every graph kind shares,
/// so the emitted arg order matches `weight_names` in `iree.rs` exactly. The base
/// order is the JAX-alphabetical down, gate, in_ln, post_ln, up, wk, wo, wq, wv;
/// then, conditionally, the k/q/v projection biases (`qkv_bias`, Qwen2), the q/k
/// norm weights (`qk_norm`, Qwen3 / Gemma3 / OLMo2/3), and the feed-forward norms.
/// `in_ln` is skipped for the OLMo post-norm style (no input norm). The new
/// conditional weights are inserted after the biases and before the FF norms, so a
/// config that has none of them (Llama / Qwen2 / Gemma2) is byte-identical.
fn take_layer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> LayerW {
    // A pure Mamba block (no FFN) has its own short weight list. A recurrent
    // layer with an FFN (Jamba) takes the general list below, its mixer last.
    if c.is_ffn_free_ssm_layer(li) {
        return recurrent::take_ssm_layer_weights(b, decls, idx, c, li);
    }
    // An RWKV7 block owns both its mixer and its channel mix (issue #3355).
    if c.layer_mixer(li) == super::config::MixerKind::Rwkv7 {
        return rwkv7::take_layer_weights(b, decls, idx, c, li);
    }
    // Kimi-Linear's KDA / MLA blocks take their own mixed weight list (issue
    // #3354); the ordering there mirrors `weights::push_kimi_layer_specs`.
    if c.weight_scheme == WeightScheme::KimiLinear {
        return kimi::take_layer_weights(b, decls, idx, c, li);
    }
    let h = c.hidden;
    // The layer's own MLP width (#4234): `c.inter` on every layer of a
    // uniform family.
    let inter = c.layer_inter(li);
    // The layer's own attention shape (#4199): identical on every layer of a
    // uniform family, per layer under a stored table.
    let la = c.layer_attn(li);
    // A KV-shared layer (#4234) reads its donor's cached K/V: it has no key
    // or value projection, no key norm and no k/v bias.
    let owns_kv = la.kv_source.is_none();
    let kv = la.kv_width();
    // `qd` is the attention output width (`o_proj` input). A `q_gate` arch's
    // `q_proj` is twice as wide because each head also emits its output gate.
    let qd = c.n_q * la.head_dim;
    let q_proj_width = if c.q_gate { 2 * qd } else { qd };
    let p = |k: &str| format!("params['layers'][{}]['{}']", li, k);
    // A dense (non-gated) MLP has no gate projection (StarCoder2); a parallel-block
    // arch has no post-attention layernorm (Cohere/Cohere2). Both are `true` for the
    // Llama family, so its arg order is unchanged. A MoE layer (issue #500) takes no
    // dense MLP weights (down/gate/up) here; its expert bank is appended last.
    let gated = !c.dense_mlp;
    let has_ffn = c.layer_has_ffn(li);
    let has_attn = c.layer_mixer(li).has_attention();
    let has_post = c.layer_has_post_mixer_norm(li);
    let moe_layer = c.is_moe_layer(li);
    // A parallel MoE layer (Gemma 4 26B-A4B, #4233) keeps its dense MLP.
    let dense_mlp = c.layer_has_dense_mlp(li);
    // The big linear projections take the packed-quantized path when enabled
    // (issue #516: `take_weight` declares packed+scales+biases and dequants in the
    // graph); the norms below stay f32. Byte-identical when unquantized / packed off.
    let down = dense_mlp.then(|| take_weight(b, decls, idx, c, h, inter, p("down")));
    let gate = (dense_mlp && gated).then(|| take_weight(b, decls, idx, c, inter, h, p("gate")));
    // input_layernorm: present unless the reordered (OLMo) post-norm drops it.
    let in_ln = c
        .has_input_norm()
        .then(|| take_norm_weight(decls, idx, c, p("in_ln")))
        .flatten();
    let post_ln = has_post
        .then(|| take_norm_weight(decls, idx, c, p("post_ln")))
        .flatten();
    let up = dense_mlp.then(|| take_weight(b, decls, idx, c, inter, h, p("up")));
    let (wk, wo, wq, wv, mla) = if !has_attn {
        (None, None, None, None, None)
    } else if let Some(m) = c.mla {
        // The shared MLA layout (issue #4197), in the order
        // `weights::push_mla_attention_specs` lists it: the q LoRA triple or
        // the direct q projection, the kv latent projection and norm, the
        // fused `kv_b` or split `embed_q` / `unembed_out` expansion, and o.
        let (q_a, q_a_norm, q_b, q) = match m.q_lora_rank {
            Some(rank) => {
                let q_a = take_weight(b, decls, idx, c, rank, h, p("mla_q_a"));
                let q_a_norm = take_arg(decls, idx, Ty::f32(vec![rank]), p("mla_q_a_norm"));
                let q_b = take_weight(b, decls, idx, c, c.n_q * m.q_head_dim(), rank, p("mla_q_b"));
                (Some(q_a), Some(q_a_norm), Some(q_b), None)
            }
            None => {
                let q = take_weight(b, decls, idx, c, c.n_q * m.q_head_dim(), h, p("mla_q"));
                (None, None, None, Some(q))
            }
        };
        let kv_a = take_weight(b, decls, idx, c, m.cache_dim(), h, p("mla_kv_a"));
        let kv_a_norm = take_arg(
            decls,
            idx,
            Ty::f32(vec![m.kv_lora_rank]),
            p("mla_kv_a_norm"),
        );
        let (kv_b, embed_q, unembed_out) = match m.kv_layout {
            mlxcel_model_spec::mla::KvLayout::Fused => {
                let kv_b = take_weight(
                    b,
                    decls,
                    idx,
                    c,
                    c.n_q * (m.qk_nope_head_dim + m.v_head_dim),
                    m.kv_lora_rank,
                    p("mla_kv_b"),
                );
                (Some(kv_b), None, None)
            }
            mlxcel_model_spec::mla::KvLayout::Split => {
                let embed_q = take_arg(
                    decls,
                    idx,
                    Ty::f32(vec![c.n_q, m.kv_lora_rank, m.qk_nope_head_dim]),
                    p("mla_embed_q"),
                );
                let unembed_out = take_arg(
                    decls,
                    idx,
                    Ty::f32(vec![c.n_q, m.v_head_dim, m.kv_lora_rank]),
                    p("mla_unembed_out"),
                );
                (None, Some(embed_q), Some(unembed_out))
            }
        };
        let o = take_weight(b, decls, idx, c, h, c.n_q * m.v_head_dim, p("mla_o"));
        (
            None,
            None,
            None,
            None,
            Some(MlaLayerW {
                q_a,
                q_a_norm,
                q_b,
                q,
                kv_a,
                kv_a_norm,
                kv_b,
                embed_q,
                unembed_out,
                o,
            }),
        )
    } else {
        let wk = owns_kv.then(|| take_weight(b, decls, idx, c, kv, h, p("wk")));
        // o_proj maps `[n_q*head_dim]` -> `[hidden]`, so its weight is `[h, qd]`.
        let wo = take_weight(b, decls, idx, c, h, qd, p("wo"));
        let wq = take_weight(b, decls, idx, c, q_proj_width, h, p("wq"));
        // A K=V layer has no value projection: its value is the key
        // projection (Gemma 4 full-attention layers, #4199).
        let wv = (owns_kv && !la.k_eq_v).then(|| take_weight(b, decls, idx, c, kv, h, p("wv")));
        (wk, Some(wo), Some(wq), wv, None)
    };
    let (bk, bq, bv) = if has_attn && c.qkv_bias {
        let bk = owns_kv.then(|| take_arg(decls, idx, Ty::f32(vec![kv]), p("bk")));
        let bq = take_arg(decls, idx, Ty::f32(vec![q_proj_width]), p("bq"));
        let bv = owns_kv.then(|| take_arg(decls, idx, Ty::f32(vec![kv]), p("bv")));
        (bk, Some(bq), bv)
    } else {
        (None, None, None)
    };
    // q/k norm weights, after the biases. Per-head (Qwen3 / Gemma3) sizes them
    // `[head_dim]`; flat (OLMo2/3) sizes them `[n_q*head_dim]` / `[n_kv*head_dim]`.
    // PLaMo 2 instead scales each head by its own `[heads, head_dim]` row.
    // Llama 4's L2 norm has no weight (#4201).
    let (q_norm, k_norm) = match c.qk_norm.filter(|_| has_attn && c.has_qk_norm_weights()) {
        Some(qn) => {
            let (qsz, ksz) = if c.plamo2.is_some() {
                (vec![c.n_q, c.head_dim], vec![c.n_kv, c.head_dim])
            } else if qn.per_head {
                (vec![la.head_dim], vec![la.head_dim])
            } else {
                (vec![qd], vec![kv])
            };
            let qn_w = take_arg(decls, idx, Ty::f32(qsz), p("q_norm"));
            let kn_w = owns_kv.then(|| take_arg(decls, idx, Ty::f32(ksz), p("k_norm")));
            (Some(qn_w), kn_w)
        }
        None => (None, None),
    };
    // Feed-forward norms. Gemma2/3 add pre AND post; OLMo2/3 add post only.
    let pre_ff_ln = c
        .has_pre_ff_norm()
        .then(|| take_norm_weight(decls, idx, c, p("pre_ff_ln")))
        .flatten();
    let post_ff_ln = c
        .has_post_ff_norm()
        .then(|| take_norm_weight(decls, idx, c, p("post_ff_ln")))
        .flatten();
    // #498 optional handles, appended after the feed-forward norms in the canonical
    // order `weight_specs` (`weights.rs`) mirrors: the LayerNorm affine biases (in_ln
    // then, when present, post_ln), the o_proj bias, then the MLP biases (down, gate,
    // up). Each is absent for the Llama family, so nothing is appended and its args
    // are unchanged.
    let in_ln_bias = c
        .norm_bias
        .then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("in_ln_bias")));
    let post_ln_bias = (c.norm_bias && has_post)
        .then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("post_ln_bias")));
    let wo_bias =
        (has_attn && c.attn_o_bias).then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("wo_bias")));
    // gpt-oss attention sinks (issue #4198), after the o_proj bias as
    // `weights::weight_specs` lists them.
    let sinks =
        (has_attn && c.attn_sinks).then(|| take_arg(decls, idx, Ty::f32(vec![c.n_q]), p("sinks")));
    let down_bias =
        (has_ffn && c.mlp_bias).then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("down_bias")));
    let gate_bias = (has_ffn && c.mlp_bias && gated)
        .then(|| take_arg(decls, idx, Ty::f32(vec![inter]), p("gate_bias")));
    let up_bias =
        (has_ffn && c.mlp_bias).then(|| take_arg(decls, idx, Ty::f32(vec![inter]), p("up_bias")));
    // The Gemma 4 layer scalar (#4199), after the biases and before the
    // expert bank, where `weight_specs` (`weights.rs`) lists it.
    let layer_scalar = c
        .layer_scalar
        .then(|| take_arg(decls, idx, Ty::f32(vec![1]), p("layer_scalar")));
    // The per-layer input embedding gate (#4234), after the layer scalar,
    // where `weight_specs` lists it.
    let ple = ple_core::take_layer_weights(b, decls, idx, c, li);
    // MoE expert bank (issue #500): router, stacked experts, optional shared expert,
    // appended after the attention weights / biases / FF norms on a MoE layer, in the
    // same order `weight_specs` (`weights.rs`) lists them so the args line up.
    let moe = moe_layer.then(|| take_moe_weights(decls, idx, c, li));
    let phi4_lora = c.phi4_lora.map(|lora| {
        let pair = |decls: &mut Vec<ArgDecl>,
                    idx: &mut usize,
                    stem: &str,
                    input: usize,
                    output: usize,
                    rank: usize,
                    scale: f32,
                    adapter: &str| {
            LoraPairW {
                a: take_arg(
                    decls,
                    idx,
                    Ty::f32(vec![rank, input]),
                    format!("params['layers'][{li}]['{stem}.lora_A.{adapter}']"),
                ),
                b: take_arg(
                    decls,
                    idx,
                    Ty::f32(vec![output, rank]),
                    format!("params['layers'][{li}]['{stem}.lora_B.{adapter}']"),
                ),
                scale,
            }
        };
        let modal =
            |decls: &mut Vec<ArgDecl>, idx: &mut usize, stem: &str, input: usize, output: usize| {
                ModalLoraW {
                    speech: pair(
                        decls,
                        idx,
                        stem,
                        input,
                        output,
                        lora.speech_rank,
                        lora.speech_scale,
                        "speech",
                    ),
                    vision: pair(
                        decls,
                        idx,
                        stem,
                        input,
                        output,
                        lora.vision_rank,
                        lora.vision_scale,
                        "vision",
                    ),
                }
            };
        Phi4LayerLoraW {
            qkv: modal(decls, idx, "qkv", h, qd + 2 * kv),
            o: modal(decls, idx, "o", qd, h),
            gate_up: modal(decls, idx, "gate_up", h, 2 * inter),
            down: modal(decls, idx, "down", inter, h),
        }
    });
    let lw = LayerW {
        down,
        gate,
        in_ln,
        post_ln,
        up,
        wk,
        wo,
        wq,
        wv,
        mla,
        bk,
        bq,
        bv,
        q_norm,
        k_norm,
        pre_ff_ln,
        post_ff_ln,
        in_ln_bias,
        post_ln_bias,
        wo_bias,
        sinks,
        down_bias,
        gate_bias,
        up_bias,
        moe,
        phi4_lora,
        ssm: (c.layer_mixer(li).is_recurrent()
            && c.layer_mixer(li) != super::config::MixerKind::GatedDelta)
            .then(|| recurrent::take_ssm_mixer_weights(b, decls, idx, c, li)),
        rwkv7: None,
        delta: (c.layer_mixer(li) == super::config::MixerKind::GatedDelta)
            .then(|| delta_model::take_delta_mixer_weights(b, decls, idx, c, li)),
        kda: None,
        layer_scalar,
        ple,
    };
    plamo2::offset_layer_norms(b, c, lw)
}

/// Declare the packed parts of a tensor the graph gathers or slices before
/// dequantizing: the packed `ui32` weight, then its scales and any affine
/// biases or NVFP4 global scales. A routed
/// expert bank (`experts = Some(E)`) is flattened to one expert per row, a plain
/// matrix keeps `[out, cols]`.
#[allow(clippy::too_many_arguments)]
fn take_packed_proj(
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    spec: QuantSpec,
    experts: Option<usize>,
    out: usize,
    in_: usize,
    loc: String,
) -> PackedProj {
    let shape = |cols: usize| match experts {
        Some(e) => vec![e, out * cols],
        None => vec![out, cols],
    };
    let packed_ty = Ty::new(shape(in_ * spec.bits / 32), "ui32");
    let meta_ty = Ty::new(shape(in_ / spec.group_size), c.quant_scale_dtype.elt());
    let packed = take_arg(decls, idx, packed_ty, loc.clone());
    let scales = take_arg(decls, idx, meta_ty.clone(), format!("{loc}.scales"));
    let format = match spec.mode {
        QuantMode::Affine => PackedFormat::Affine {
            biases: take_arg(decls, idx, meta_ty, format!("{loc}.biases")),
        },
        QuantMode::Mxfp4 => PackedFormat::Mxfp4,
        QuantMode::Mxfp8 => PackedFormat::Mxfp8,
        QuantMode::Nvfp4 => PackedFormat::Nvfp4 {
            global_scale: spec.global_scale.then(|| {
                let ty = Ty::new(vec![experts.unwrap_or(1), 1], "f32");
                take_arg(decls, idx, ty, format!("{loc}.global_scale"))
            }),
        },
    };
    PackedProj {
        parts: PackedParts {
            packed,
            scales,
            format,
        },
        experts,
        out,
        in_,
        bits: spec.bits,
        group_size: spec.group_size,
    }
}

/// Append a MoE layer's expert-bank args (issue #500): the router `[E, H]`, the
/// three stacked expert projections `[E, I, H]` / `[E, I, H]` / `[E, H, I]`, and,
/// when the family has a shared expert, its `[Is, H]` / `[Is, H]` / `[H, Is]` SwiGLU
/// plus, for a gated shared expert (Qwen2-MoE), its `[1, H]` gate. The order mirrors
/// `weight_specs` (`weights.rs`) so the loaded buffers line up with the emitted args.
///
/// With the packed expert bank (issue #3585, `Config::packed_expert_bank`) each
/// routed and shared-expert projection is instead its packed parts, packed then
/// scales then any biases or global scale, in the same position: a routed bank flattened to
/// `[E, out * in_packed]` / `[E, out * n_groups]`, a shared projection
/// `[out, in_packed]` / `[out, n_groups]`, each sized by the projection's own spec
/// (`Config::packed_expert_spec`, issue #4298). The router and the shared expert's
/// sigmoid gate stay f32 in both modes.
fn take_moe_weights(decls: &mut Vec<ArgDecl>, idx: &mut usize, c: &Config, li: usize) -> MoeLayerW {
    let m = c.moe.as_ref().expect("a MoE layer has a MoeConfig");
    let h = c.hidden;
    let e = m.n_experts;
    let i = m.intermediate;
    let p = |k: &str| format!("params['layers'][{}]['{}']", li, k);
    // One `[out, in]` projection: of every routed expert, or of the shared one.
    let proj = |decls: &mut Vec<ArgDecl>,
                idx: &mut usize,
                slot: ExpertSlot,
                out: usize,
                in_: usize,
                loc: String| {
        let experts = (!slot.is_shared()).then_some(e);
        match c.packed_expert_spec(li, slot) {
            None => {
                let shape = match experts {
                    Some(e) => vec![e, out, in_],
                    None => vec![out, in_],
                };
                StoredWeight::Dense(take_arg(decls, idx, Ty::f32(shape), loc))
            }
            Some(spec) => StoredWeight::Packed(take_packed_proj(
                decls, idx, c, spec, experts, out, in_, loc,
            )),
        }
    };
    let router = take_arg(decls, idx, Ty::f32(vec![e, h]), p("moe_router"));
    // Gemma 4's router scales (issue #4233), right after the router.
    let (router_scale, per_expert_scale) = match m.scoring {
        MoeScoring::TopKSoftmax {
            scaled_input,
            per_expert_scale,
        } => (
            scaled_input.then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("moe_router_scale"))),
            per_expert_scale
                .then(|| take_arg(decls, idx, Ty::f32(vec![e]), p("moe_per_expert_scale"))),
        ),
        _ => (None, None),
    };
    let correction_bias = match m.scoring {
        MoeScoring::Sigmoid {
            correction_bias: true,
            ..
        } => Some(take_arg(
            decls,
            idx,
            Ty::f32(vec![e]),
            p("moe_correction_bias"),
        )),
        // ERNIE stores its `moe_statics` bias `[1, E]` (issue #4196).
        MoeScoring::SoftmaxCorrected => Some(take_arg(
            decls,
            idx,
            Ty::f32(vec![1, e]),
            p("moe_correction_bias"),
        )),
        _ => None,
    };
    let w_gate = m
        .expert_act
        .has_gate()
        .then(|| proj(decls, idx, ExpertSlot::Gate, i, h, p("moe_gate")));
    let w_up = proj(decls, idx, ExpertSlot::Up, i, h, p("moe_up"));
    let w_down = proj(decls, idx, ExpertSlot::Down, h, i, p("moe_down"));
    let shared = if let Some(sh) = m.shared {
        let is = sh.intermediate;
        let gate = m.expert_act.has_gate().then(|| {
            proj(
                decls,
                idx,
                ExpertSlot::SharedGate,
                is,
                h,
                p("moe_shared_gate"),
            )
        });
        let up = proj(decls, idx, ExpertSlot::SharedUp, is, h, p("moe_shared_up"));
        let down = proj(
            decls,
            idx,
            ExpertSlot::SharedDown,
            h,
            is,
            p("moe_shared_down"),
        );
        let expert_gate = if sh.gated {
            Some(take_arg(
                decls,
                idx,
                Ty::f32(vec![1, h]),
                p("moe_shared_expert_gate"),
            ))
        } else {
            None
        };
        Some(MoeSharedW {
            gate,
            up,
            down,
            expert_gate,
        })
    } else {
        None
    };
    // gpt-oss router and expert biases (issue #4198), last in the layer, in
    // the order `weights::weight_specs` lists them. Always f32.
    let bias = m.expert_bias.then(|| MoeBiasW {
        router: take_arg(decls, idx, Ty::f32(vec![e]), p("moe_router_bias")),
        gate: m
            .expert_act
            .has_gate()
            .then(|| take_arg(decls, idx, Ty::f32(vec![e, i]), p("moe_gate_bias"))),
        up: take_arg(decls, idx, Ty::f32(vec![e, i]), p("moe_up_bias")),
        down: take_arg(decls, idx, Ty::f32(vec![e, h]), p("moe_down_bias")),
    });
    // A parallel block's three extra norms (Gemma 4, issue #4233), last.
    let parallel_norms = m.parallel_dense.then(|| {
        [
            "moe_post_dense_ln",
            "moe_pre_experts_ln",
            "moe_post_experts_ln",
        ]
        .map(|name| take_arg(decls, idx, Ty::f32(vec![h]), p(name)))
    });
    MoeLayerW {
        router,
        correction_bias,
        w_gate,
        w_up,
        w_down,
        shared,
        bias,
        router_scale,
        per_expert_scale,
        parallel_norms,
    }
}

/// Add an optional q/k/v projection bias to a single-token `[K]` projection (the
/// single-sequence decode path). When the bias is absent (Llama) this emits no op
/// and returns the projection unchanged.
fn add_proj_bias(b: &mut Builder, x: Val, bias: &Option<Val>) -> Val {
    match bias {
        Some(bias) => b.add(&x, bias),
        None => x,
    }
}

/// Add an optional q/k/v projection bias to `[N, K]` projections (the prefill /
/// batched / ragged paths): the `[K]` bias broadcasts over the leading row axis.
/// No-op (and no emitted op) when the bias is absent.
fn add_proj_bias_seq(b: &mut Builder, x: Val, bias: &Option<Val>, n: usize, k: usize) -> Val {
    match bias {
        Some(bias) => {
            let bb = b.broadcast(bias, &[1], vec![n, k]);
            b.add(&x, &bb)
        }
        None => x,
    }
}

fn build_arg_schema(b: &mut Builder, c: &Config, scalar_abi: bool) -> (Vec<ArgDecl>, Args) {
    let h = c.hidden;
    let v = c.vocab;

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;

    let embed = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![v, h]),
        "params['embed']".into(),
    );
    let final_norm = take_norm_weight(&mut decls, &mut idx, c, "params['final_norm']".into());
    let final_norm = final_norm.map(|w| plamo2::offset_final_norm(b, c, w));
    let final_norm_bias = take_final_norm_bias(&mut decls, &mut idx, c);
    let lm_head = take_lm_head(&mut decls, &mut idx, c, b);
    // Model-level per-layer input embedding weights (#4234), after the head
    // and before the layers, where `weight_specs` lists them.
    let ple = ple_core::take_model_weights(b, &mut decls, &mut idx, c);

    let mut layers = Vec::with_capacity(c.n_layers);
    for li in 0..c.n_layers {
        layers.push(take_layer_weights(b, &mut decls, &mut idx, c, li));
    }

    let adapter_mode = c.phi4_lora.map(|_| {
        take_arg(
            &mut decls,
            &mut idx,
            Ty::scalar("i32"),
            "adapter_mode".into(),
        )
    });
    // Issue #3060: the single-sequence decode passes token, position and
    // cache_len as ABI-level `i32` values instead of rank-0 tensor arguments.
    // M-RoPE carries a `tensor<3xi32>` position, so that path keeps all three
    // buffer arguments (and its residual staging) and the shim's capability
    // probe stays a single on/off signal. `phi4` adapter_mode stays a tensor
    // argument too (out of scope).
    let token = if scalar_abi {
        take_abi_scalar_arg(b, &mut decls, &mut idx, "token".into())
    } else {
        take_arg(&mut decls, &mut idx, Ty::scalar("i32"), "token".into())
    };
    let pos = if scalar_abi {
        take_abi_scalar_arg(b, &mut decls, &mut idx, "pos".into())
    } else {
        take_arg(
            &mut decls,
            &mut idx,
            Ty::new(if c.uses_mrope() { vec![3] } else { vec![] }, "i32"),
            "pos".into(),
        )
    };
    let cache_len = if scalar_abi {
        take_abi_scalar_arg(b, &mut decls, &mut idx, "cache_len".into())
    } else {
        take_arg(&mut decls, &mut idx, Ty::scalar("i32"), "cache_len".into())
    };
    let kcache = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ]),
        "kcache".into(),
    );
    let vcache = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ]),
        "vcache".into(),
    );

    (
        decls,
        Args {
            embed,
            final_norm,
            final_norm_bias,
            lm_head,
            ple,
            layers,
            adapter_mode,
            token,
            pos,
            cache_len,
            kcache,
            vcache,
        },
    )
}

/// The checkpoint shape of every weight the loader reads for `c`, in
/// [`weight_specs`](crate::weights::weight_specs) order, taken from the graphs'
/// own argument declarations (issue #4272). The shapes are the logical
/// (unpacked) ones in the checkpoint's `[out, in]` layout whatever packing or
/// projection layout `c` selected; a row-band spec gets its band's shape.
///
/// # Errors
/// When the graph declares fewer arguments than there are specs.
pub(crate) fn graph_weight_shapes(
    c: &Config,
) -> Result<Vec<(crate::weights::WeightSpec, Vec<usize>)>, String> {
    let mut logical = c.clone();
    logical.projection_layout = ProjectionLayout::OutIn;
    logical.packed_args = false;
    logical.set_packed_experts(None);
    logical.packed_ple = false;
    logical.native_head = false;
    let mut b = Builder::new().with_projection_layout(ProjectionLayout::OutIn);
    let (decls, _) = build_arg_schema(&mut b, &logical, false);
    pair_weight_shapes(
        crate::weights::weight_specs(&logical),
        decls.into_iter().map(|decl| decl.ty.shape).collect(),
    )
}

/// Pair each spec with the shape of the argument at its position. Arguments
/// past the weights (token, positions, caches) are dropped.
pub(super) fn pair_weight_shapes(
    specs: Vec<crate::weights::WeightSpec>,
    shapes: Vec<Vec<usize>>,
) -> Result<Vec<(crate::weights::WeightSpec, Vec<usize>)>, String> {
    if shapes.len() < specs.len() {
        return Err(format!(
            "the graph declares {} arguments for {} checkpoint weights",
            shapes.len(),
            specs.len()
        ));
    }
    Ok(specs.into_iter().zip(shapes).collect())
}

pub(super) fn render_signature(decls: &[ArgDecl]) -> String {
    let parts: Vec<String> = decls
        .iter()
        .enumerate()
        .map(|(i, d)| {
            // Issue #3060: an ABI scalar renders as the bare element type, so
            // IREE passes it in the VM call instead of a buffer view.
            let ty = if d.abi_scalar {
                d.ty.elt.to_string()
            } else {
                d.ty.render()
            };
            format!("%arg{}: {} loc(\"{}\")", i, ty, d.loc)
        })
        .collect();
    parts.join(", ")
}

/// Shared scalar/table constants, emitted once at the top of the body. Crate-
/// visible so the sibling `moe` module (issue #500) reads the shared scalars
/// (`zero`, `one`, `neg_inf`) it needs for the router softmax / top-k masking.
pub(crate) struct Consts {
    /// Shared Metal expert IDs for reductions in every MoE layer (#4475).
    pub(super) router_indices: Option<Val>,
    /// Global RoPE tables; `None` for an attention-free config (issue #3338),
    /// which has no rotary width and no attention layer to read them.
    cos_table: Option<Val>,
    sin_table: Option<Val>,
    /// Gemma3 / OLMo3 local RoPE tables (`Some` only when the config has a local
    /// base), used by the sliding (local) layers; the global layers keep the
    /// `cos_table` / `sin_table`. Emitted only when present, so single-RoPE
    /// families are byte-identical.
    cos_local: Option<Val>,
    sin_local: Option<Val>,
    pub(crate) zero: Val,
    pub(crate) one: Val,
    pub(crate) neg_inf: Val,
    neg_big: Val,
    eps: Val,
    hidden_f: Val,
    scale: Val,
    c0: Val,
    /// One i32 index per layer visit, the start of a KV slab on the slab axis.
    layer_idx: Vec<Val>,
}

impl Consts {
    /// The global RoPE cos table. Every caller is an attention path, which an
    /// attention-free config never reaches.
    fn cos_table(&self) -> &Val {
        self.cos_table
            .as_ref()
            .expect("RoPE tables exist for every config with an attention layer")
    }

    /// The global RoPE sin table (see [`Consts::cos_table`]).
    fn sin_table(&self) -> &Val {
        self.sin_table
            .as_ref()
            .expect("RoPE tables exist for every config with an attention layer")
    }
}

fn emit_consts(b: &mut Builder, c: &Config) -> Consts {
    let seq = c.context_capacity;
    // The rotary width (`head_dim`, or the smaller `rotary_dim` for a partial-RoPE
    // arch like StableLM). The Llama family has `rot == head_dim`, so its tables are
    // byte-identical. An attention-free config emits no table.
    let rot = c.rope_table_width(RopeTableId::Global);
    let rot_local = c.rope_table_width(RopeTableId::Local);
    let (cos_table, sin_table) = if c.has_kv_cache() {
        let (cos, sin) = rope::rope_tables(c, seq);
        (
            Some(b.const_tensor_f32(&cos, vec![seq, rot])),
            Some(b.const_tensor_f32(&sin, vec![seq, rot])),
        )
    } else {
        (None, None)
    };
    // Gemma3 / OLMo3 local RoPE tables (distinct base for the sliding layers).
    let (cos_local, sin_local) = match c.rope_local_base {
        Some(base) => {
            let (cl, sl) = rope::rope_tables_local(c, seq, base);
            (
                Some(b.const_tensor_f32(&cl, vec![seq, rot_local])),
                Some(b.const_tensor_f32(&sl, vec![seq, rot_local])),
            )
        }
        None => (None, None),
    };
    let zero = b.const_f32(0.0);
    let one = b.const_f32(1.0);
    let neg_inf = b.const_f32(f32::NEG_INFINITY);
    let neg_big = b.const_f32(-1e30);
    let eps = b.const_f32(c.eps);
    let hidden_f = b.const_f32(c.hidden as f32);
    let scale = b.const_f32(c.scale());
    let c0 = b.const_i32(0);
    let layer_idx: Vec<Val> = (0..c.visit_count())
        .map(|i| b.const_i32(i as i32))
        .collect();
    let router_indices = c
        .moe
        .as_ref()
        .filter(|m| c.metal_router && m.n_experts >= 64)
        .map(|m| {
            let width = i32::try_from(m.n_experts).expect("expert count fits i32");
            let indices: Vec<_> = (0..width).collect();
            b.const_tensor_i32(&indices, vec![m.n_experts])
        });
    Consts {
        router_indices,
        cos_table,
        sin_table,
        cos_local,
        sin_local,
        zero,
        one,
        neg_inf,
        neg_big,
        eps,
        hidden_f,
        scale,
        c0,
        layer_idx,
    }
}

/// RMSNorm: x * rsqrt(mean(x*x) + eps) * w, all over the single feature axis.
/// `w` is `None` for a norm without a weight, which has nothing to multiply by.
fn rms_norm(b: &mut Builder, x: &Val, w: Option<&Val>, k: &Consts, hidden: usize) -> Val {
    let sq = b.multiply(x, x);
    let ssum = b.reduce_add(&sq, 0, &k.zero); // scalar
    let mean = b.divide(&ssum, &k.hidden_f); // scalar
    let meps = b.add(&mean, &k.eps);
    let r = b.rsqrt(&meps);
    let rb = b.broadcast(&r, &[], vec![hidden]);
    let xr = b.multiply(x, &rb);
    match w {
        Some(w) => b.multiply(&xr, w),
        None => xr,
    }
}

/// Gemma `(1 + weight)` norm scale (`weight + 1` over a `[dim]` feature axis).
/// Gemma stores the RMSNorm weight offset by one, so the Gemma paths pass
/// `gemma_norm_w(...)` where the other families pass the raw weight.
fn gemma_norm_w(b: &mut Builder, w: &Val, k: &Consts, dim: usize) -> Val {
    let one = b.broadcast(&k.one, &[], vec![dim]);
    b.add(w, &one)
}

/// The RMSNorm weight to feed `rms_norm`: `1 + w` for the Gemma family, the raw
/// `w` otherwise. A `Val` clone is just a handle copy (no emitted op), so the
/// non-Gemma graphs are unchanged.
fn norm_w(b: &mut Builder, w: &Val, c: &Config, k: &Consts, hidden: usize) -> Val {
    if c.norm_one_plus {
        gemma_norm_w(b, w, k, hidden)
    } else {
        w.clone()
    }
}

/// [`norm_w`] of a norm the config places in the block, or of the final norm:
/// `None` for a norm without a weight ([`Config::norm_weightless`]).
fn scale_norm_w(b: &mut Builder, w: &Option<Val>, c: &Config, k: &Consts) -> Option<Val> {
    assert!(
        w.is_some() || c.norm_weightless,
        "a norm with a weight has its argument"
    );
    w.as_ref().map(|w| norm_w(b, w, c, k, c.hidden))
}

/// Single-token (`[hidden]`) normalization: RMSNorm (the Llama family, byte-exact
/// `rms_norm`) or, for a LayerNorm arch (`c.layernorm`, issue #498), mean-subtract
/// LayerNorm `w * (x - mean) * rsqrt(var + eps)` with an optional affine `bias`.
/// The RMSNorm branch never carries a bias, so it delegates to `rms_norm` and is
/// unchanged.
fn normalize(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    x: &Val,
    w: Option<&Val>,
    bias: Option<&Val>,
    hidden: usize,
) -> Val {
    if !c.layernorm {
        return rms_norm(b, x, w, k, hidden);
    }
    let sum = b.reduce_add(x, 0, &k.zero); // scalar
    let mean = b.divide(&sum, &k.hidden_f);
    let mean_b = b.broadcast(&mean, &[], vec![hidden]);
    let xc = b.subtract(x, &mean_b);
    let sq = b.multiply(&xc, &xc);
    let ssum = b.reduce_add(&sq, 0, &k.zero);
    let var = b.divide(&ssum, &k.hidden_f);
    let veps = b.add(&var, &k.eps);
    let r = b.rsqrt(&veps);
    let rb = b.broadcast(&r, &[], vec![hidden]);
    let xn = b.multiply(&xc, &rb);
    let out = match w {
        Some(w) => b.multiply(&xn, w),
        None => xn,
    };
    match bias {
        Some(bb) => b.add(&out, bb),
        None => out,
    }
}

/// Per-row (`[n, hidden]`) normalization: RMSNorm (byte-exact `rms_norm_seq`) or
/// mean-subtract LayerNorm with an optional affine `bias` (issue #498).
#[allow(clippy::too_many_arguments)]
fn normalize_seq(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    x: &Val,
    w: Option<&Val>,
    bias: Option<&Val>,
    n: usize,
    hidden: usize,
) -> Val {
    if !c.layernorm {
        return rms_norm_seq(b, x, w, k, n, hidden);
    }
    let sum = b.reduce_add(x, 1, &k.zero); // [n]
    let hb = b.broadcast(&k.hidden_f, &[], vec![n]);
    let mean = b.divide(&sum, &hb);
    let mean_b = b.broadcast(&mean, &[0], vec![n, hidden]);
    let xc = b.subtract(x, &mean_b);
    let sq = b.multiply(&xc, &xc);
    let ssum = b.reduce_add(&sq, 1, &k.zero); // [n]
    let var = b.divide(&ssum, &hb);
    let epsb = b.broadcast(&k.eps, &[], vec![n]);
    let veps = b.add(&var, &epsb);
    let r = b.rsqrt(&veps); // [n]
    let rb = b.broadcast(&r, &[0], vec![n, hidden]);
    let xn = b.multiply(&xc, &rb);
    let out = match w {
        Some(w) => {
            let wb = b.broadcast(w, &[1], vec![n, hidden]);
            b.multiply(&xn, &wb)
        }
        None => xn,
    };
    match bias {
        Some(bb) => {
            let bbc = b.broadcast(bb, &[1], vec![n, hidden]);
            b.add(&out, &bbc)
        }
        None => out,
    }
}

/// The weightless half of [`last_axis_rms_norm`]: `x * rsqrt(mean(x^2) + eps)`
/// over the last axis. Gemma 4's `v_norm` is exactly this (#4199).
pub(super) fn last_axis_rms(b: &mut Builder, x: &Val, k: &Consts) -> Val {
    last_axis_rms_with(b, x, &k.zero, &k.eps)
}

fn last_axis_rms_with(b: &mut Builder, x: &Val, zero: &Val, eps: &Val) -> Val {
    let shape = x.ty.shape.clone();
    let last = shape.len() - 1;
    let d = shape[last];
    let lead: Vec<usize> = (0..last).collect();
    let df = b.const_f32(d as f32);
    let sq = b.multiply(x, x);
    let ssum = b.reduce_add(&sq, last, zero); // [..lead..]
    let red_shape = ssum.ty.shape.clone();
    let dfb = b.broadcast(&df, &[], red_shape.clone());
    let mean = b.divide(&ssum, &dfb);
    let epsb = b.broadcast(eps, &[], red_shape);
    let meps = b.add(&mean, &epsb);
    let r = b.rsqrt(&meps);
    let rb = b.broadcast(&r, &lead, shape);
    b.multiply(x, &rb)
}

/// Qwen4 normalizes each H-wide stream separately, but the learned scale
/// spans the full n*H width. The loader already folded the one into `scale`.
pub(super) fn grouped_rms_norm(
    b: &mut Builder,
    x: &Val,
    scale: &Val,
    streams: usize,
    hidden: usize,
    epsilon: f32,
) -> Val {
    assert!(streams > 0 && hidden > 0 && epsilon.is_finite() && epsilon > 0.0);
    let mut shape = x.ty.shape.clone();
    assert_eq!(shape.pop(), Some(streams * hidden));
    assert_eq!(scale.ty.shape, [streams * hidden]);
    let last = shape.len();
    shape.extend([streams, hidden]);
    let grouped = b.reshape(x, shape);
    let zero = b.const_f32(0.0);
    let eps = b.const_f32(epsilon);
    let normalized = last_axis_rms_with(b, &grouped, &zero, &eps);
    let flat = b.reshape(&normalized, x.ty.shape.clone());
    let weight = b.broadcast(scale, &[last], x.ty.shape.clone());
    b.multiply(&flat, &weight)
}

/// RMSNorm over the LAST axis of `x` (any rank), with `w` broadcast over that axis
/// and the optional Gemma `(1+w)` offset. The one helper serves both q/k-norm
/// flavors: per-head norm passes the head-shaped tensor `[.., heads, d]` (reduce
/// over `d`, weight `[d]`), while flat norm passes the folded `[.., heads*d]`
/// (reduce over `heads*d`, weight `[heads*d]`). Emitted only on a `qk_norm` arch,
/// so every existing graph is unchanged.
pub(super) fn last_axis_rms_norm(
    b: &mut Builder,
    x: &Val,
    w: &Val,
    k: &Consts,
    one_plus: bool,
) -> Val {
    let shape = x.ty.shape.clone();
    let last = shape.len() - 1;
    let d = shape[last];
    let xr = last_axis_rms(b, x, k);
    let wv = if one_plus {
        gemma_norm_w(b, w, k, d)
    } else {
        w.clone()
    };
    let wb = b.broadcast(&wv, &[last], shape);
    b.multiply(&xr, &wb)
}

/// Fold the last two axes of a head-shaped tensor `[.., heads, d]` into
/// `[.., heads*d]` (the flat q/k-norm feature layout).
fn fold_heads(b: &mut Builder, x: &Val) -> Val {
    let mut shape = x.ty.shape.clone();
    let d = shape.pop().expect("head dim");
    let heads = shape.pop().expect("head count");
    shape.push(heads * d);
    b.reshape(x, shape)
}

/// Apply the reserved q/k normalization (issue #494 hook), if the arch has one, to
/// the projected q / k before RoPE. Per-head (Qwen3 / Gemma3) norms each head over
/// `head_dim`; flat (OLMo2/3) folds the heads into the feature axis, norms the
/// whole `[.., heads*d]`, and unfolds. `q` is `[.., n_q, d]` and `kk` is
/// `[.., n_kv, d]` (single decode has no leading axis; the seq paths carry `[N,
/// ...]`). No-op (and no emitted op) for a config without `qk_norm`.
fn apply_qk_norm(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    li: usize,
    q: Val,
    kk: Val,
) -> (Val, Val) {
    let Some(qn) = c.layer_qk_norm(li) else {
        return (q, kk);
    };
    if c.plamo2.is_some() {
        return plamo2::head_scaled_qk_norm(b, lw, q, kk);
    }
    if qn.weightless {
        // Llama 4's `Llama4TextL2Norm` (#4201): each head over `head_dim`,
        // no weight, `eps = rms_norm_eps`.
        return (last_axis_rms(b, &q, k), last_axis_rms(b, &kk, k));
    }
    let qw = lw
        .q_norm
        .as_ref()
        .expect("qk_norm arch has a q_norm weight");
    let kw = lw
        .k_norm
        .as_ref()
        .expect("qk_norm arch has a k_norm weight");
    let q = qk_norm_one(b, k, qn, &q, qw);
    let kk = qk_norm_one(b, k, qn, &kk, kw);
    (q, kk)
}

/// The q/k RMSNorm of one projection `x` (`[.., heads, d]`) with weight `w`:
/// per head over `d`, or flat over the folded `[.., heads*d]`. Shared by the
/// q and k halves of [`apply_qk_norm`] and by a KV-shared layer, which norms
/// only its query (#4234).
fn qk_norm_one(b: &mut Builder, k: &Consts, qn: super::config::QkNorm, x: &Val, w: &Val) -> Val {
    if qn.per_head {
        last_axis_rms_norm(b, x, w, k, qn.one_plus)
    } else {
        // Flat: fold heads into the feature axis, norm, unfold back to head layout.
        let shape = x.ty.shape.clone();
        let folded = fold_heads(b, x);
        let normed = last_axis_rms_norm(b, &folded, w, k, qn.one_plus);
        b.reshape(&normed, shape)
    }
}

/// Gemma2 `gelu_pytorch_tanh` activation, elementwise over `x` (any shape):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub(super) fn gelu_tanh(b: &mut Builder, x: &Val) -> Val {
    let shape = x.ty.shape.clone();
    let bc = |b: &mut Builder, v: f32, shape: &[usize]| {
        let c = b.const_f32(v);
        b.broadcast(&c, &[], shape.to_vec())
    };
    let c0 = bc(b, (2.0f64 / std::f64::consts::PI).sqrt() as f32, &shape);
    let c1 = bc(b, 0.044715, &shape);
    let half = bc(b, 0.5, &shape);
    let one = bc(b, 1.0, &shape);
    let x2 = b.multiply(x, x);
    let x3 = b.multiply(&x2, x);
    let c1x3 = b.multiply(&c1, &x3);
    let inner1 = b.add(x, &c1x3);
    let inner = b.multiply(&c0, &inner1);
    let t = b.tanh(&inner);
    let onept = b.add(&one, &t);
    let hx = b.multiply(&half, x);
    b.multiply(&hx, &onept)
}

/// Gemma2 logit soft-cap, elementwise over `x`: `cap * tanh(x / cap)`.
fn softcap(b: &mut Builder, x: &Val, cap: f32) -> Val {
    let shape = x.ty.shape.clone();
    let capc = b.const_f32(cap);
    let capb = b.broadcast(&capc, &[], shape);
    let xd = b.divide(x, &capb);
    let t = b.tanh(&xd);
    b.multiply(&t, &capb)
}

/// `silu(x) = x * sigmoid(x)`, `sigmoid(z) = 1/(1+exp(-z))`, at any rank (the
/// `one` broadcast uses `x`'s own shape, so this emits the exact op sequence the
/// single-token and seq MLP paths inlined). Byte-identical to those inlines.
fn silu(b: &mut Builder, k: &Consts, x: &Val) -> Val {
    let neg = b.negate(x);
    let ex = b.exponential(&neg);
    let one_b = b.broadcast(&k.one, &[], x.ty.shape.clone());
    let denom = b.add(&one_b, &ex);
    let sig = b.divide(&one_b, &denom);
    b.multiply(x, &sig)
}

/// Scale a sublayer output by the arch's per-residual multiplier before its
/// residual add (Granite `residual_multiplier`, MiniCPM `scale_depth/sqrt(L)`,
/// issue #498). A no-op (and no emitted op) for the Llama family (`None`), so its
/// graphs are unchanged. Shape-agnostic (broadcasts to the output's own shape).
fn scale_residual(b: &mut Builder, c: &Config, x: Val) -> Val {
    match c.residual_multiplier {
        Some(m) => {
            let mc = b.const_f32(m);
            let mb = b.broadcast(&mc, &[], x.ty.shape.clone());
            b.multiply(&x, &mb)
        }
        None => x,
    }
}

/// Apply the arch's final-logit scaling to `[V]` (single/prefill) or `[B, V]`
/// (ragged) logits: the Gemma2 soft-cap, then a Cohere `logit_scale` multiply,
/// then a Granite / MiniCPM divide. Each is per-arch exclusive and `None` for the
/// Llama family, so its logits are unchanged.
fn apply_logit_scale(b: &mut Builder, c: &Config, logits: Val) -> Val {
    let logits = match c.final_logit_softcap {
        Some(cap) => softcap(b, &logits, cap),
        None => logits,
    };
    let logits = match c.logit_mul {
        Some(m) => {
            let mc = b.const_f32(m);
            let mb = b.broadcast(&mc, &[], logits.ty.shape.clone());
            b.multiply(&logits, &mb)
        }
        None => logits,
    };
    match c.logit_div {
        Some(d) => {
            let dc = b.const_f32(d);
            let db = b.broadcast(&dc, &[], logits.ty.shape.clone());
            b.divide(&logits, &db)
        }
        None => logits,
    }
}

/// Scale the gathered input embeddings: the Gemma family by `sqrt(hidden)`
/// (`embed_scale`), and Granite / MiniCPM by `embedding_multiplier` / `scale_emb`
/// (issue #498). `shape` is the activation shape at the graph kind's rank (`[H]`
/// single, `[N, H]` seq). Both are no-ops (no emitted op) for the Llama family, so
/// its graphs are unchanged.
fn scale_embedding(b: &mut Builder, c: &Config, x: Val, shape: Vec<usize>) -> Val {
    let mut x = x;
    if c.embed_scale {
        let norm = b.const_f32(c.embed_normalizer());
        let nb = b.broadcast(&norm, &[], shape.clone());
        x = b.multiply(&x, &nb);
    }
    if let Some(em) = c.embedding_multiplier {
        let emc = b.const_f32(em);
        let emb = b.broadcast(&emc, &[], shape);
        x = b.multiply(&x, &emb);
    }
    x
}

/// The per-layer MLP compute given a pre-normed input `hn`, returning the MLP
/// output (the `down` projection) WITHOUT the residual add. Handles the gated
/// SwiGLU (Llama family: `down(silu(gate(hn)) * up(hn))`), the Gemma GeGLU
/// (`gelu_tanh`, driven by `mlp_geglu`) with the Gemma2/3 and OLMo2/3
/// `post_feedforward_layernorm` (`has_post_ff_norm`), and the dense (non-gated)
/// StarCoder2 MLP (`c_proj(gelu_tanh(c_fc(hn)))`), plus the optional MLP biases
/// (issue #498). `layout` supplies the rank (single vs seq). For the Llama family
/// this emits the exact `gate, up, silu, mul, down` op sequence the paths inlined,
/// byte-identical.
/// The fused gate/up LoRA delta, if this layer has one.
fn gate_up_lora(b: &mut Builder, layout: &AttnLayout, lw: &LayerW, hn: &Val) -> Option<Val> {
    lw.phi4_lora
        .as_ref()
        .map(|lora| layout.modal_lora_delta(b, hn, &lora.gate_up))
}

/// Add the gate half of a fused gate/up LoRA delta.
fn up_down_delta_gate(b: &mut Builder, gate: Val, delta: &Option<Val>, inter: usize) -> Val {
    match delta {
        Some(delta) if delta.ty.shape.len() == 1 => {
            let delta = b.slice(delta, &[(0, inter)]);
            b.add(&gate, &delta)
        }
        Some(delta) => {
            let rows = delta.ty.shape[0];
            let delta = b.slice(delta, &[(0, rows), (0, inter)]);
            b.add(&gate, &delta)
        }
        None => gate,
    }
}

/// Add the up half of a fused gate/up LoRA delta.
fn up_down_delta_up(b: &mut Builder, up: Val, delta: &Option<Val>, inter: usize) -> Val {
    match delta {
        Some(delta) if delta.ty.shape.len() == 1 => {
            let delta = b.slice(delta, &[(inter, 2 * inter)]);
            b.add(&up, &delta)
        }
        Some(delta) => {
            let rows = delta.ty.shape[0];
            let delta = b.slice(delta, &[(0, rows), (inter, 2 * inter)]);
            b.add(&up, &delta)
        }
        None => up,
    }
}

fn emit_mlp_body(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    hn: &Val,
    lw: &LayerW,
) -> Val {
    let down = emit_mlp_core(b, c, k, layout, hn, lw);
    if c.dense_mlp {
        return down;
    }
    if c.has_post_ff_norm() {
        let w = scale_norm_w(b, &lw.post_ff_ln, c, k);
        layout.norm(b, c, k, &down, w.as_ref(), None)
    } else {
        down
    }
}

/// [`emit_mlp_body`] without the `post_feedforward_layernorm`: the MLP's
/// `down` output (with its biases). A parallel MoE layer (Gemma 4, #4233)
/// norms it with its own `post_feedforward_layernorm_1` instead.
fn emit_mlp_core(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    hn: &Val,
    lw: &LayerW,
) -> Val {
    if c.dense_mlp {
        // Dense (StarCoder2): up == c_fc, then gelu, then down == c_proj. No gate.
        let up = layout.linear(b, hn, LayerW::dense(&lw.up));
        let up = layout.add_bias(b, up, lw.up_bias.as_ref());
        let act = match c.dense_mlp_activation {
            super::config::DenseMlpActivation::Gelu => gelu_tanh(b, &up),
            super::config::DenseMlpActivation::Relu2 => {
                let zero = b.broadcast(&k.zero, &[], up.ty.shape.clone());
                let relu = b.maximum(&up, &zero);
                b.multiply(&relu, &relu)
            }
        };
        let down = layout.linear(b, &act, LayerW::dense(&lw.down));
        return layout.add_bias(b, down, lw.down_bias.as_ref());
    }
    // An mlx-lm Falcon-H1 conversion's gate and down biases lack
    // `mlp_multipliers` (#3806).
    let (gate_bias, down_bias) = match &c.falcon_h1 {
        Some(f) => (
            super::falcon_h1_config::owed_bias(b, lw.gate_bias.as_ref(), f.mlx_gaps.mlp_bias[0]),
            super::falcon_h1_config::owed_bias(b, lw.down_bias.as_ref(), f.mlx_gaps.mlp_bias[1]),
        ),
        None => (lw.gate_bias.clone(), lw.down_bias.clone()),
    };
    let (gate, up) = match layout {
        // issue #2895: single decode fuses gate and up into one native dispatch
        // when both weights are packed. The seq kinds keep the original op order
        // (gate projection, delta, bias, then up) so their goldens stay
        // byte-identical.
        AttnLayout::Single { .. } => {
            let (gate, up) = b.gate_up_proj(
                hn,
                lw.gate.as_ref().expect("gated MLP has a gate"),
                LayerW::dense(&lw.up),
            );
            let delta = gate_up_lora(b, layout, lw, hn);
            let gate = up_down_delta_gate(b, gate, &delta, c.inter);
            let gate = layout.add_bias(b, gate, gate_bias.as_ref());
            let up = up_down_delta_up(b, up, &delta, c.inter);
            let up = layout.add_bias(b, up, lw.up_bias.as_ref());
            (gate, up)
        }
        _ => {
            let gate_w = lw.gate.as_ref().expect("gated MLP has a gate");
            let up_w = LayerW::dense(&lw.up);
            if b.packed_group(&[gate_w, up_w]).is_some() {
                // issue #2922: the ragged batch engine projects gate and up in one
                // multi-row launch when both weights are packed, so the per-layer
                // launch count does not grow with the batch.
                let (gate, up) = b.gate_up_proj(hn, gate_w, up_w);
                let delta = gate_up_lora(b, layout, lw, hn);
                let gate = up_down_delta_gate(b, gate, &delta, c.inter);
                let gate = layout.add_bias(b, gate, gate_bias.as_ref());
                let up = up_down_delta_up(b, up, &delta, c.inter);
                let up = layout.add_bias(b, up, lw.up_bias.as_ref());
                (gate, up)
            } else {
                let gate = b.linear_seq_proj(hn, gate_w);
                let delta = gate_up_lora(b, layout, lw, hn);
                let gate = up_down_delta_gate(b, gate, &delta, c.inter);
                let gate = layout.add_bias(b, gate, gate_bias.as_ref());
                let up = b.linear_seq_proj(hn, up_w);
                let up = up_down_delta_up(b, up, &delta, c.inter);
                let up = layout.add_bias(b, up, lw.up_bias.as_ref());
                (gate, up)
            }
        }
    };
    let gate = c
        .falcon_h1
        .as_ref()
        .map_or_else(|| gate.clone(), |f| super::ssm::scale(b, &gate, f.mlp[0]));
    let act = if c.mlp_geglu {
        gelu_tanh(b, &gate)
    } else {
        silu(b, k, &gate)
    };
    let act = b.multiply(&act, &up);
    let down = layout.linear(b, &act, LayerW::dense(&lw.down));
    let down = match &lw.phi4_lora {
        Some(lora) => {
            let delta = layout.modal_lora_delta(b, &act, &lora.down);
            b.add(&down, &delta)
        }
        None => down,
    };
    let down = layout.add_bias(b, down, down_bias.as_ref());
    c.falcon_h1
        .as_ref()
        .map_or_else(|| down.clone(), |f| super::ssm::scale(b, &down, f.mlp[1]))
}

/// The per-layer FFN body over the pre-normed hidden `hn`, returning the FFN output
/// WITHOUT the residual add (the transformer layer owns the residual): the MoE FFN
/// block (issue #500, `moe_block` over the routed + optional shared experts) on a
/// MoE layer, else the dense SwiGLU / GeGLU / dense-MLP body ([`emit_mlp_body`]). On
/// a dense layer it forwards straight to `emit_mlp_body`, so every dense graph stays
/// byte-for-byte identical. The MoE primitive is seq-only (`[N, H]`); the single-
/// token decode rank is `[H]`, so this reshapes `[H]` to `[1, H]` and back there.
///
/// `x` is the residual `hn` was normed from. Only a parallel MoE layer
/// (Gemma 4 26B-A4B, #4233, [`emit_parallel_moe_ffn`]) reads it.
#[allow(clippy::too_many_arguments)]
fn emit_ffn_body(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    x: &Val,
    hn: &Val,
    lw: &LayerW,
    li: usize,
) -> Val {
    if !c.is_moe_layer(li) {
        return emit_mlp_body(b, c, k, layout, hn, lw);
    }
    if c.is_parallel_moe_layer(li) {
        return emit_parallel_moe_ffn(b, c, k, layout, x, hn, lw);
    }
    emit_moe_rows(b, c, k, layout, hn, None, lw)
}

/// The MoE block at the layout's rank over the normed hidden `hn`, routing on
/// `router_in` when the router has its own input ([`moe::moe_block`]).
fn emit_moe_rows(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    hn: &Val,
    router_in: Option<&Val>,
    lw: &LayerW,
) -> Val {
    let m = c.moe.as_ref().expect("a MoE layer has a MoeConfig");
    let mw = lw.moe.as_ref().expect("a MoE layer has expert weights");
    let h = c.hidden;
    match layout {
        AttnLayout::Single { .. } => {
            let hn1 = b.reshape(hn, vec![1, h]);
            let router1 = router_in.map(|x| b.reshape(x, vec![1, h]));
            let out = moe::moe_block(
                b,
                c,
                m,
                mw,
                k,
                &hn1,
                router1.as_ref(),
                1,
                MoeDispatch::Decode,
            );
            b.reshape(&out, vec![h])
        }
        AttnLayout::Ragged { bsz, .. } => {
            moe::moe_block(b, c, m, mw, k, hn, router_in, *bsz, MoeDispatch::Decode)
        }
        AttnLayout::Prefill { lp, .. } => moe::moe_block(
            b,
            c,
            m,
            mw,
            k,
            hn,
            router_in,
            *lp,
            MoeDispatch::Prefill { chunk: None },
        ),
    }
}

/// A parallel MoE layer's FFN (Gemma 4 26B-A4B, #4233,
/// [`super::config::MoeConfig::parallel_dense`]) over the post-attention
/// residual `x` and its `pre_feedforward_layernorm` output `hn`:
///
/// ```text
/// h1 = post_feedforward_layernorm_1(mlp(hn))
/// h2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x)))  // routed on x
/// ffn = post_feedforward_layernorm(h1 + h2)
/// ```
///
/// The same at every layout's rank; the layer scalar and the residual stay
/// with the decoder layer.
fn emit_parallel_moe_ffn(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    x: &Val,
    hn: &Val,
    lw: &LayerW,
) -> Val {
    let [post_dense, pre_experts, post_experts] = lw
        .moe
        .as_ref()
        .and_then(|mw| mw.parallel_norms.as_ref())
        .expect("a parallel MoE layer has its three extra norms");
    let h = c.hidden;
    let dense = emit_mlp_core(b, c, k, layout, hn, lw);
    let w = norm_w(b, post_dense, c, k, h);
    let h1 = layout.norm(b, c, k, &dense, Some(&w), None);
    let w = norm_w(b, pre_experts, c, k, h);
    let experts_in = layout.norm(b, c, k, x, Some(&w), None);
    let routed = emit_moe_rows(b, c, k, layout, &experts_in, Some(x), lw);
    let w = norm_w(b, post_experts, c, k, h);
    let h2 = layout.norm(b, c, k, &routed, Some(&w), None);
    let sum = b.add(&h1, &h2);
    let w = scale_norm_w(b, &lw.post_ff_ln, c, k);
    layout.norm(b, c, k, &sum, w.as_ref(), None)
}

/// The sequential MLP's pre-norm at the layout's rank: the RAW residual for the
/// OLMo reordered post-norm (whose MLP consumes the residual and norms its OUTPUT),
/// the `pre_feedforward_layernorm` for Gemma2/3, else the `post_attention_layernorm`
/// (with its LayerNorm bias for a LayerNorm arch). Only the sequential block calls
/// this; a parallel-block arch reuses the shared `input_layernorm` output instead.
/// Byte-identical to the inlined pre-MLP norm for the Llama family.
fn mlp_pre_norm(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    x: &Val,
    lw: &LayerW,
) -> Val {
    match c.norm_style {
        NormStyle::OlmoPost => x.clone(),
        NormStyle::GemmaFf => arch_norm(b, c, k, layout, x, &lw.pre_ff_ln, None),
        NormStyle::Plain => arch_norm(b, c, k, layout, x, &lw.post_ln, lw.post_ln_bias.as_ref()),
    }
}

/// Select the RoPE (cos, sin) tensors for a layer: the local-base pair on a local
/// (sliding) layer of a dual-RoPE config, else the global pair. `local` is
/// [`Config::local_rope_layer`]; a single-RoPE config carries `None` locals, so
/// this returns the global pair and the emit is byte-identical.
fn pick_rope<'a>(
    local: bool,
    cos: &'a Val,
    sin: &'a Val,
    cos_local: &'a Option<Val>,
    sin_local: &'a Option<Val>,
) -> (&'a Val, &'a Val) {
    if local {
        (
            cos_local.as_ref().unwrap_or(cos),
            sin_local.as_ref().unwrap_or(sin),
        )
    } else {
        (cos, sin)
    }
}

/// HF RoPE on x:[heads, d]; cos/sin are [rd] for the position (`rd` = rotary
/// width). Full RoPE (`rd == d`) rotates the whole head; partial RoPE (StableLM,
/// `rd < d`) rotates only the first `rd` of each head and passes the rest through.
/// The rotation convention (half-split / interleaved) comes from `c` (issue #498).
/// For a full-rope, half-split arch (Llama family) this emits the exact op sequence
/// the path inlined, byte-identical.
fn apply_rope(
    b: &mut Builder,
    c: &Config,
    la: &LayerAttn,
    x: &Val,
    cos: &Val,
    sin: &Val,
    heads: usize,
) -> Val {
    let d = la.head_dim;
    let rd = la.rotary_width;
    if rd == d {
        return rotate(b, c, x, cos, sin, heads, rd);
    }
    let x_rot = b.slice(x, &[(0, heads), (0, rd)]);
    let x_pass = b.slice(x, &[(0, heads), (rd, d)]);
    let rotated = rotate(b, c, &x_rot, cos, sin, heads, rd);
    b.concatenate(&rotated, &x_pass, 1)
}

/// The core RoPE rotation on x:[heads, rd] with cos/sin [rd]. Half-split
/// (`concat(-x2, x1)`, Llama) or interleaved (per adjacent pair `(2i, 2i+1)`:
/// `[-x_odd, x_even]`, Cohere). Byte-identical to the inlined half-split for the
/// Llama family.
fn rotate(
    b: &mut Builder,
    c: &Config,
    x: &Val,
    cos: &Val,
    sin: &Val,
    heads: usize,
    rd: usize,
) -> Val {
    let cos_b = b.broadcast(cos, &[1], vec![heads, rd]);
    let sin_b = b.broadcast(sin, &[1], vec![heads, rd]);
    let xc = b.multiply(x, &cos_b);
    let rh = if c.rope_interleaved {
        let xr = b.reshape(x, vec![heads, rd / 2, 2]);
        let even = b.slice(&xr, &[(0, heads), (0, rd / 2), (0, 1)]);
        let odd = b.slice(&xr, &[(0, heads), (0, rd / 2), (1, 2)]);
        let neg_odd = b.negate(&odd);
        let st = b.concatenate(&neg_odd, &even, 2);
        b.reshape(&st, vec![heads, rd])
    } else {
        let half = rd / 2;
        let x1 = b.slice(x, &[(0, heads), (0, half)]);
        let x2 = b.slice(x, &[(0, heads), (half, rd)]);
        let nx2 = b.negate(&x2);
        b.concatenate(&nx2, &x1, 1)
    };
    let rs = b.multiply(&rh, &sin_b);
    b.add(&xc, &rs)
}

// ===========================================================================
// shared per-layer attention core (issue #494)
// ===========================================================================
//
// One driver, [`emit_attention`], emits the complete per-layer attention block
// (input norm, q/k/v projection + bias, RoPE, KV cache write/read, GQA scores,
// scale, soft-cap, mask, softmax, context, o_proj, post-attn norm, residual) for
// the single-sequence decode, ragged decode, and prefill graph kinds. The
// architecture-level surface (the norm offset, the projection bias, the
// attention scale, the Gemma2 soft-cap and post-attn norm, and the reserved
// per-head q/k-norm hook) lives in the driver and its shared free helpers, so a
// new dense family customizes attention once and reaches all three paths
// together. The graph-kind-specific layout (activation rank, RoPE tables and
// their broadcast, KV cache indexing, GQA `dot_general` dims, softmax axis) is
// supplied per kind by [`AttnLayout`]. Each method emits the exact op sequence
// the path previously inlined, so every existing graph stays byte-for-byte
// identical. The uniform-B batched decode is a superseded Stage-1 graph off the
// serve path and keeps its own inline attention (out of this refactor's scope).

/// The graph-kind-specific attention layout: everything that differs between the
/// single-sequence, ragged, and prefill paths. Each variant owns the per-graph
/// constants its methods read (the RoPE cos/sin tensors, the additive key mask,
/// and any per-row index vectors), all built once in the graph's head before the
/// layer loop. `mask` is the global causal mask every layer uses; `mask_local` is
/// the Gemma2 sliding-window mask (issue #495), `Some` only for a windowed config
/// and selected on the local (even) layers by [`AttnLayout::add_mask`].
enum AttnLayout {
    /// Single-token decode: rank-reduced activations (`[heads, d]`), a shared
    /// `[d]` RoPE vector, an `[S]` key mask, and a shared-offset KV write at
    /// `cache_len`.
    Single {
        adapter_mode: Option<Val>,
        cos: Val,
        sin: Val,
        /// Gemma3 / OLMo3 local-base RoPE vectors for the sliding layers (`Some`
        /// only for a dual-RoPE config); the global layers use `cos` / `sin`.
        cos_local: Option<Val>,
        sin_local: Option<Val>,
        mask: Val,
        mask_local: Option<Val>,
        cache_len: Val,
        /// The query scale at the decode position (a scalar), `Some` only
        /// under `Config::attn_temperature` (Llama 4, Ministral 3).
        qscale: Option<Val>,
    },
    /// Ragged (continuous-batching) decode: `[B, ...]` activations, a per-row
    /// `[B, d]` RoPE gather, a per-row `[B, S]` mask, and an unrolled per-row KV
    /// write at each row's own `pos[b]`.
    Ragged {
        bsz: usize,
        adapter_mode: Option<Val>,
        cos: Val,
        sin: Val,
        cos_local: Option<Val>,
        sin_local: Option<Val>,
        mask: Val,
        mask_local: Option<Val>,
        pos: Val,
        row_idx: Vec<Val>,
        /// The per-row `[B]` query scale (`Config::attn_temperature`).
        qscale: Option<Val>,
    },
    /// Prefill: `[Lp, ...]` activations, a per-position `[Lp, d]` RoPE gather, an
    /// `[Lp, Lp]` causal mask, and a whole-block KV write into the zero cache.
    /// Scores read the freshly projected K/V directly (no cache read-back).
    Prefill {
        lp: usize,
        adapter_mode: Option<Val>,
        cos: Val,
        sin: Val,
        cos_local: Option<Val>,
        sin_local: Option<Val>,
        mask: Val,
        mask_local: Option<Val>,
        /// The per-position `[Lp]` query scale (`Config::attn_temperature`).
        qscale: Option<Val>,
        /// The cached rows before this chunk (issue #4417); `None` in a
        /// one-pass prefill, whose block is the whole prompt.
        past: Option<PrefillPast>,
    },
}

fn qkv_post(
    b: &mut Builder,
    val: Val,
    lora: &Option<Val>,
    delta_range: (usize, usize),
    bias: &Option<Val>,
    heads: usize,
    d: usize,
) -> Val {
    let val = match lora {
        Some(delta) => {
            let delta = b.slice(delta, &[delta_range]);
            b.add(&val, &delta)
        }
        None => val,
    };
    let val = add_proj_bias(b, val, bias);
    b.reshape(&val, vec![heads, d])
}

impl AttnLayout {
    /// The position-dependent query scale (Llama 4, Ministral 3).
    fn qscale(&self) -> Option<&Val> {
        match self {
            Self::Single { qscale, .. }
            | Self::Ragged { qscale, .. }
            | Self::Prefill { qscale, .. } => qscale.as_ref(),
        }
    }

    fn adapter_mode(&self) -> Option<&Val> {
        match self {
            Self::Single { adapter_mode, .. }
            | Self::Ragged { adapter_mode, .. }
            | Self::Prefill { adapter_mode, .. } => adapter_mode.as_ref(),
        }
    }

    fn adapter_predicate(&self, b: &mut Builder, code: i32, output_shape: &[usize]) -> Option<Val> {
        let mode = self.adapter_mode()?;
        let code = b.const_i32(code);
        let code = if mode.ty.shape.is_empty() {
            code
        } else {
            b.broadcast(&code, &[], mode.ty.shape.clone())
        };
        let predicate = b.compare("EQ", mode, &code, "SIGNED");
        Some(if predicate.ty.shape == output_shape {
            predicate
        } else if predicate.ty.shape.is_empty() {
            b.broadcast(&predicate, &[], output_shape.to_vec())
        } else {
            b.broadcast(&predicate, &[0], output_shape.to_vec())
        })
    }

    fn lora_branch(&self, b: &mut Builder, x: &Val, pair: &LoraPairW) -> Val {
        // Phi4MM adapter tensors are declared by `modal` in the checkpoint's
        // `[out, in]` layout in every projection layout, and the loader uploads
        // them as `Whole` specs that it never transposes (issue #3362), so this
        // branch keeps the untransposed helpers (issue #2859).
        let delta = match self {
            AttnLayout::Single { .. } => {
                let low_rank = b.linear(x, &pair.a);
                b.linear(&low_rank, &pair.b)
            }
            _ => {
                let low_rank = b.linear_seq(x, &pair.a);
                b.linear_seq(&low_rank, &pair.b)
            }
        };
        let scale = b.const_f32(pair.scale);
        let scale = b.broadcast(&scale, &[], delta.ty.shape.clone());
        b.multiply(&delta, &scale)
    }

    /// Compute a Phi4MM adapter delta without mutating resident base weights.
    /// Mode 0 is language/base-only, 1 speech, and 2 vision (including the
    /// official mixed vision-speech policy).
    fn modal_lora_delta(&self, b: &mut Builder, x: &Val, lora: &ModalLoraW) -> Val {
        let speech = self.lora_branch(b, x, &lora.speech);
        let vision = self.lora_branch(b, x, &lora.vision);
        let shape = speech.ty.shape.clone();
        let zero = b.const_f32(0.0);
        let zeros = b.broadcast(&zero, &[], shape.clone());
        let speech_predicate = self
            .adapter_predicate(b, 1, &shape)
            .expect("Phi4MM LoRA requires an adapter-mode graph input");
        let vision_predicate = self
            .adapter_predicate(b, 2, &shape)
            .expect("Phi4MM LoRA requires an adapter-mode graph input");
        let speech = b.select(&speech_predicate, &speech, &zeros);
        let vision = b.select(&vision_predicate, &vision, &zeros);
        b.add(&speech, &vision)
    }

    /// Normalization at this kind's activation rank (rank-reduced for single
    /// decode, per-row otherwise): RMSNorm for the Llama family, mean-subtract
    /// LayerNorm with the optional `bias` for a LayerNorm arch (issue #498).
    fn norm(
        &self,
        b: &mut Builder,
        c: &Config,
        k: &Consts,
        x: &Val,
        w: Option<&Val>,
        bias: Option<&Val>,
    ) -> Val {
        match self {
            AttnLayout::Single { .. } => normalize(b, c, k, x, w, bias, c.hidden),
            AttnLayout::Ragged { bsz, .. } => normalize_seq(b, c, k, x, w, bias, *bsz, c.hidden),
            AttnLayout::Prefill { lp, .. } => normalize_seq(b, c, k, x, w, bias, *lp, c.hidden),
        }
    }

    /// A rank-aware linear over a transposed projection weight (issue #2859):
    /// `[K] -> [N]` for single decode, `[L, K] -> [L, N]` for the seq kinds.
    fn linear(&self, b: &mut Builder, x: &Val, w: &Val) -> Val {
        match self {
            AttnLayout::Single { .. } => b.linear_proj(x, w),
            _ => b.linear_seq_proj(x, w),
        }
    }

    /// Add an optional projection/MLP bias at this kind's rank: a plain `[K]` add
    /// for single decode, a `[K] -> [N, K]` broadcast-add for the seq kinds. A
    /// no-op (no emitted op) when the bias is absent, keeping the Llama family
    /// byte-identical.
    fn add_bias(&self, b: &mut Builder, x: Val, bias: Option<&Val>) -> Val {
        match bias {
            None => x,
            Some(bb) => match self {
                AttnLayout::Single { .. } => b.add(&x, bb),
                _ => {
                    let n = x.ty.shape[0];
                    let kdim = x.ty.shape[1];
                    let bbc = b.broadcast(bb, &[1], vec![n, kdim]);
                    b.add(&x, &bbc)
                }
            },
        }
    }

    /// Add the q/k/v LoRA delta and bias, then reshape to `[heads, d]` (issue #2895
    /// moved the shared post-processing here so both the fused and per-projection
    /// forms emit it identically).
    /// Project q/k/v, add the optional q/k/v bias, and reshape to head layout
    /// (`[heads, d]` single; `[N, heads, d]` seq). RoPE is applied separately so
    /// a future per-head q/k norm can slot in between (see [`emit_attention`]).
    ///
    /// The fourth result is the per-head output gate of a `q_gate` arch
    /// (Qwen3-Next / Qwen3.5 `attn_output_gate`): the `q_proj` emits `[query |
    /// gate]` per head, and the caller multiplies the attention output by
    /// `sigmoid(gate)` before `o_proj` (issue #3353). `None` for every other
    /// family, so their graphs are unchanged.
    ///
    /// `bv` is the `v_proj` bias added here: `lw.bv`, or `None` when the caller
    /// scales `W_v x` before adding the bias itself (an mlx-lm Falcon-H1
    /// conversion, #3806).
    fn project_qkv(
        &self,
        b: &mut Builder,
        c: &Config,
        la: &LayerAttn,
        hn: &Val,
        lw: &LayerW,
        bv: &Option<Val>,
    ) -> (Val, Val, Val, Option<Val>) {
        let d = la.head_dim;
        let (nq, nkv) = (c.n_q, la.n_kv);
        if la.k_eq_v {
            return self.project_qk_shared_value(b, c, la, hn, lw);
        }
        match self {
            AttnLayout::Single { .. } => {
                if c.q_gate {
                    // [nq*2d] -> [nq, 2d] -> query [nq,d] and gate [nq,d].
                    let wq = lw.wq.as_ref().expect("ordinary q projection");
                    let qproj = b.linear_proj(hn, wq);
                    let qproj = add_proj_bias(b, qproj, &lw.bq);
                    let qproj = b.reshape(&qproj, vec![nq, 2 * d]);
                    let q = b.slice(&qproj, &[(0, nq), (0, d)]);
                    let gate = b.slice(&qproj, &[(0, nq), (d, 2 * d)]);
                    let kk = b.linear_proj(hn, lw.wk.as_ref().expect("ordinary k projection"));
                    let kk = qkv_post(b, kk, &None, (0, 0), &lw.bk, nkv, d);
                    let vv = b.linear_proj(hn, lw.wv.as_ref().expect("ordinary v projection"));
                    let vv = qkv_post(b, vv, &None, (0, 0), bv, nkv, d);
                    return (q, kk, vv, Some(gate));
                }
                let lora = lw
                    .phi4_lora
                    .as_ref()
                    .map(|lora| self.modal_lora_delta(b, hn, &lora.qkv));
                let wq = lw.wq.as_ref().expect("ordinary q projection");
                let wk = lw.wk.as_ref().expect("ordinary k projection");
                let wv = lw.wv.as_ref().expect("ordinary v projection");
                let q_range = (0, nq * d);
                let k_range = (nq * d, nq * d + nkv * d);
                let v_range = (nq * d + nkv * d, nq * d + 2 * nkv * d);
                // issue #2895: one dispatch for all three when the weights are
                // packed. The unfused path keeps the original per-projection op
                // order so the committed decode golden stays byte-identical.
                if let Some(operands) = b.packed_group(&[wq, wk, wv]) {
                    let outs = b.native_qmv_multi(hn, &operands);
                    (
                        qkv_post(b, outs[0].clone(), &lora, q_range, &lw.bq, nq, d),
                        qkv_post(b, outs[1].clone(), &lora, k_range, &lw.bk, nkv, d),
                        qkv_post(b, outs[2].clone(), &lora, v_range, bv, nkv, d),
                        None,
                    )
                } else {
                    let q = b.linear_proj(hn, wq);
                    let q = qkv_post(b, q, &lora, q_range, &lw.bq, nq, d);
                    let kk = b.linear_proj(hn, wk);
                    let kk = qkv_post(b, kk, &lora, k_range, &lw.bk, nkv, d);
                    let vv = b.linear_proj(hn, wv);
                    let vv = qkv_post(b, vv, &lora, v_range, bv, nkv, d);
                    (q, kk, vv, None)
                }
            }
            AttnLayout::Ragged { bsz, .. } => self.project_qkv_seq(b, c, la, hn, lw, bv, *bsz),
            AttnLayout::Prefill { lp, .. } => self.project_qkv_seq(b, c, la, hn, lw, bv, *lp),
        }
    }

    /// The projection of a K=V layer (Gemma 4 full-attention layers, #4199):
    /// q and k as usual, and the value is the raw key projection, taken
    /// before the key is normalized and rotated. Such a layer has no
    /// `v_proj`, no LoRA and no output gate.
    fn project_qk_shared_value(
        &self,
        b: &mut Builder,
        c: &Config,
        la: &LayerAttn,
        hn: &Val,
        lw: &LayerW,
    ) -> (Val, Val, Val, Option<Val>) {
        let d = la.head_dim;
        let (nq, nkv) = (c.n_q, la.n_kv);
        let wq = lw.wq.as_ref().expect("ordinary q projection");
        let wk = lw.wk.as_ref().expect("ordinary k projection");
        let rows = match self {
            AttnLayout::Single { .. } => None,
            AttnLayout::Ragged { bsz, .. } => Some(*bsz),
            AttnLayout::Prefill { lp, .. } => Some(*lp),
        };
        let q = self.linear(b, hn, wq);
        let q = self.add_bias(b, q, lw.bq.as_ref());
        let kk = self.linear(b, hn, wk);
        let kk = self.add_bias(b, kk, lw.bk.as_ref());
        let (q_shape, k_shape) = match rows {
            None => (vec![nq, d], vec![nkv, d]),
            Some(n) => (vec![n, nq, d], vec![n, nkv, d]),
        };
        let q = b.reshape(&q, q_shape);
        let kk = b.reshape(&kk, k_shape);
        let vv = kk.clone();
        (q, kk, vv, None)
    }

    /// The projection of a KV-shared layer (#4234): its query only, in head
    /// layout. The keys and values come from the donor layer's cache slab.
    fn project_q(&self, b: &mut Builder, c: &Config, la: &LayerAttn, hn: &Val, lw: &LayerW) -> Val {
        let wq = lw.wq.as_ref().expect("ordinary q projection");
        let q = self.linear(b, hn, wq);
        let q = self.add_bias(b, q, lw.bq.as_ref());
        let shape = match self {
            AttnLayout::Single { .. } => vec![c.n_q, la.head_dim],
            AttnLayout::Ragged { bsz, .. } => vec![*bsz, c.n_q, la.head_dim],
            AttnLayout::Prefill { lp, .. } => vec![*lp, c.n_q, la.head_dim],
        };
        b.reshape(&q, shape)
    }

    /// The `[N, ...]` (seq) q/k/v projection shared by ragged decode and prefill.
    #[allow(clippy::too_many_arguments)]
    fn project_qkv_seq(
        &self,
        b: &mut Builder,
        c: &Config,
        la: &LayerAttn,
        hn: &Val,
        lw: &LayerW,
        bv: &Option<Val>,
        n: usize,
    ) -> (Val, Val, Val, Option<Val>) {
        let d = la.head_dim;
        let (nq, nkv) = (c.n_q, la.n_kv);
        if c.q_gate {
            // [n, nq*2d] -> [n, nq, 2d] -> query and gate [n, nq, d].
            let wq = lw.wq.as_ref().expect("ordinary q projection");
            let qproj = b.linear_seq_proj(hn, wq);
            let qproj = add_proj_bias_seq(b, qproj, &lw.bq, n, 2 * nq * d);
            let qproj = b.reshape(&qproj, vec![n, nq, 2 * d]);
            let q = b.slice(&qproj, &[(0, n), (0, nq), (0, d)]);
            let gate = b.slice(&qproj, &[(0, n), (0, nq), (d, 2 * d)]);
            let kk = b.linear_seq_proj(hn, lw.wk.as_ref().expect("ordinary k projection"));
            let kk = add_proj_bias_seq(b, kk, &lw.bk, n, nkv * d);
            let kk = b.reshape(&kk, vec![n, nkv, d]);
            let vv = b.linear_seq_proj(hn, lw.wv.as_ref().expect("ordinary v projection"));
            let vv = add_proj_bias_seq(b, vv, bv, n, nkv * d);
            let vv = b.reshape(&vv, vec![n, nkv, d]);
            return (q, kk, vv, Some(gate));
        }
        let lora = lw
            .phi4_lora
            .as_ref()
            .map(|lora| self.modal_lora_delta(b, hn, &lora.qkv));
        // issue #2922: the ragged batch engine projects q, k and v in one
        // multi-row launch when all three weights are packed, so the launch count
        // per layer does not grow with B. The unfused path below keeps the
        // original op order for the graphs that never run the dispatch.
        if let Some(operands) = b.packed_group(&[
            lw.wq.as_ref().expect("ordinary q projection"),
            lw.wk.as_ref().expect("ordinary k projection"),
            lw.wv.as_ref().expect("ordinary v projection"),
        ]) {
            let mut outs = b.native_qmv_rows(hn, &operands);
            let vv = outs.pop().expect("q/k/v dispatch results");
            let kk = outs.pop().expect("q/k/v dispatch results");
            let q = outs.pop().expect("q/k/v dispatch results");
            let q = match &lora {
                Some(delta) => {
                    let delta = b.slice(delta, &[(0, n), (0, nq * d)]);
                    b.add(&q, &delta)
                }
                None => q,
            };
            let q = add_proj_bias_seq(b, q, &lw.bq, n, nq * d);
            let q = b.reshape(&q, vec![n, nq, d]);
            let kk = match &lora {
                Some(delta) => {
                    let delta = b.slice(delta, &[(0, n), (nq * d, nq * d + nkv * d)]);
                    b.add(&kk, &delta)
                }
                None => kk,
            };
            let kk = add_proj_bias_seq(b, kk, &lw.bk, n, nkv * d);
            let kk = b.reshape(&kk, vec![n, nkv, d]);
            let vv = match &lora {
                Some(delta) => {
                    let delta = b.slice(delta, &[(0, n), (nq * d + nkv * d, nq * d + 2 * nkv * d)]);
                    b.add(&vv, &delta)
                }
                None => vv,
            };
            let vv = add_proj_bias_seq(b, vv, bv, n, nkv * d);
            let vv = b.reshape(&vv, vec![n, nkv, d]);
            return (q, kk, vv, None);
        }
        let q = b.linear_seq_proj(hn, lw.wq.as_ref().expect("ordinary q projection"));
        let q = match &lora {
            Some(delta) => {
                let delta = b.slice(delta, &[(0, n), (0, nq * d)]);
                b.add(&q, &delta)
            }
            None => q,
        };
        let q = add_proj_bias_seq(b, q, &lw.bq, n, nq * d);
        let q = b.reshape(&q, vec![n, nq, d]);
        let kk = b.linear_seq_proj(hn, lw.wk.as_ref().expect("ordinary k projection"));
        let kk = match &lora {
            Some(delta) => {
                let delta = b.slice(delta, &[(0, n), (nq * d, nq * d + nkv * d)]);
                b.add(&kk, &delta)
            }
            None => kk,
        };
        let kk = add_proj_bias_seq(b, kk, &lw.bk, n, nkv * d);
        let kk = b.reshape(&kk, vec![n, nkv, d]);
        let vv = b.linear_seq_proj(hn, lw.wv.as_ref().expect("ordinary v projection"));
        let vv = match &lora {
            Some(delta) => {
                let delta = b.slice(delta, &[(0, n), (nq * d + nkv * d, nq * d + 2 * nkv * d)]);
                b.add(&vv, &delta)
            }
            None => vv,
        };
        let vv = add_proj_bias_seq(b, vv, bv, n, nkv * d);
        let vv = b.reshape(&vv, vec![n, nkv, d]);
        (q, kk, vv, None)
    }

    /// Apply this kind's RoPE to q and k for layer `li` (v is never rotated). A
    /// dual-RoPE config (Gemma3 / OLMo3) selects the local-base table on a sliding
    /// layer and the global table on a full layer; single-RoPE configs always use
    /// the global table (byte-identical to before). `li` is unused for the latter.
    fn rope_qk(&self, b: &mut Builder, c: &Config, li: usize, q: &Val, kk: &Val) -> (Val, Val) {
        let nkv = c.layer_attn(li).n_kv;
        let q = self.rope_one(b, c, li, q, c.n_q);
        let kk = self.rope_one(b, c, li, kk, nkv);
        (q, kk)
    }

    /// Layer `li`'s RoPE on one head-shaped projection of `heads` heads: the
    /// q or k half of [`Self::rope_qk`], and the whole rotation of a
    /// KV-shared layer, whose cached key is already rotated (#4234).
    fn rope_one(&self, b: &mut Builder, c: &Config, li: usize, x: &Val, heads: usize) -> Val {
        let la = &c.layer_attn(li);
        let local = c.local_rope_layer(li);
        match self {
            AttnLayout::Single {
                cos,
                sin,
                cos_local,
                sin_local,
                ..
            } => {
                let (cos, sin) = pick_rope(local, cos, sin, cos_local, sin_local);
                apply_rope(b, c, la, x, cos, sin, heads)
            }
            AttnLayout::Ragged {
                bsz,
                cos,
                sin,
                cos_local,
                sin_local,
                ..
            } => {
                let (cos, sin) = pick_rope(local, cos, sin, cos_local, sin_local);
                apply_rope_seq(b, c, la, x, cos, sin, *bsz, heads)
            }
            AttnLayout::Prefill {
                lp,
                cos,
                sin,
                cos_local,
                sin_local,
                ..
            } => {
                let (cos, sin) = pick_rope(local, cos, sin, cos_local, sin_local);
                apply_rope_seq(b, c, la, x, cos, sin, *lp, heads)
            }
        }
    }

    /// Write the new K/V into the cache and return the (K, V) tensors the scores
    /// read: the freshly projected block for prefill (no read-back), the layer's
    /// cache slab otherwise. Mutates `kcache` / `vcache` in place.
    #[allow(clippy::too_many_arguments)]
    fn write_read_kv(
        &self,
        b: &mut Builder,
        k: &Consts,
        c: &Config,
        visit: &LayerVisit,
        kk: &Val,
        vv: &Val,
        kcache: &mut Val,
        vcache: &mut Val,
    ) -> (Val, Val) {
        self.write_kv(b, k, c, visit, kk, vv, kcache, vcache);
        match self {
            AttnLayout::Prefill { past: None, .. } => (kk.clone(), vv.clone()),
            AttnLayout::Prefill {
                past: Some(past), ..
            } => past.join(b, c, visit, kk, vv),
            _ => self.read_kv(b, c, visit, kcache, vcache),
        }
    }

    /// Write a visit's new K/V into its cache slab.
    #[allow(clippy::too_many_arguments)]
    fn write_kv(
        &self,
        b: &mut Builder,
        k: &Consts,
        c: &Config,
        visit: &LayerVisit,
        kk: &Val,
        vv: &Val,
        kcache: &mut Val,
        vcache: &mut Val,
    ) {
        // The layer's `(heads, width)` slice of a cache row and its own head
        // layout (#4199). A uniform family's slice is the whole `[n_kv,
        // head_dim]` row, so `(ch, cw) == (nkv, d)` and the reshapes below
        // are the ones it always emitted.
        let la = c.layer_attn(visit.layer);
        let (ch, cw) = c.kv_row_dims(visit.layer);
        let slab = visit.kv_slab.expect("attention layer has a KV row");
        let d = la.head_dim;
        let nkv = la.n_kv;
        match self {
            AttnLayout::Single { cache_len, .. } => {
                // Issue #2886: the cache global is stored in the contraction
                // precision, so only the new row is narrowed here instead of
                // IREE converting the whole slab on every read.
                let k_upd = b.reshape(kk, vec![1, 1, ch, cw]);
                let k_upd = narrow_cache_row(b, k_upd);
                *kcache = b.dynamic_update_slice(
                    &*kcache,
                    &k_upd,
                    &[&k.layer_idx[slab], cache_len, &k.c0, &k.c0],
                );
                let v_upd = b.reshape(vv, vec![1, 1, ch, cw]);
                let v_upd = narrow_cache_row(b, v_upd);
                *vcache = b.dynamic_update_slice(
                    &*vcache,
                    &v_upd,
                    &[&k.layer_idx[slab], cache_len, &k.c0, &k.c0],
                );
            }
            AttnLayout::Ragged {
                bsz, pos, row_idx, ..
            } => {
                // Row r writes its `[1,1,1,nkv,d]` K/V at `[r, slab, pos[r]]`. `r`
                // indexes both the row consts and the (r, r+1) slice ranges, so a
                // plain iterator does not fit; keep the range loop.
                #[allow(clippy::needless_range_loop)]
                for r in 0..*bsz {
                    let pos_r = b.slice(pos, &[(r, r + 1)]);
                    let pos_r = b.reshape(&pos_r, vec![]);
                    let kk_r = b.slice(kk, &[(r, r + 1), (0, nkv), (0, d)]);
                    let kk_upd = b.reshape(&kk_r, vec![1, 1, 1, ch, cw]);
                    *kcache = b.dynamic_update_slice(
                        &*kcache,
                        &kk_upd,
                        &[&row_idx[r], &k.layer_idx[slab], &pos_r, &k.c0, &k.c0],
                    );
                    let vv_r = b.slice(vv, &[(r, r + 1), (0, nkv), (0, d)]);
                    let vv_upd = b.reshape(&vv_r, vec![1, 1, 1, ch, cw]);
                    *vcache = b.dynamic_update_slice(
                        &*vcache,
                        &vv_upd,
                        &[&row_idx[r], &k.layer_idx[slab], &pos_r, &k.c0, &k.c0],
                    );
                }
            }
            AttnLayout::Prefill { lp, .. } => {
                let k_upd = b.reshape(kk, vec![1, *lp, ch, cw]);
                *kcache = b.dynamic_update_slice(
                    &*kcache,
                    &k_upd,
                    &[&k.layer_idx[slab], &k.c0, &k.c0, &k.c0],
                );
                let v_upd = b.reshape(vv, vec![1, *lp, ch, cw]);
                *vcache = b.dynamic_update_slice(
                    &*vcache,
                    &v_upd,
                    &[&k.layer_idx[slab], &k.c0, &k.c0, &k.c0],
                );
            }
        }
    }

    /// The (K, V) slab a visit scores against, read from the cache in the
    /// layer's own head layout: its own slab after [`Self::write_kv`], or its
    /// donor's for a KV-shared layer (#4234). The donor has a lower index, so
    /// its write of the current step is already in `kcache` / `vcache`.
    fn read_kv(
        &self,
        b: &mut Builder,
        c: &Config,
        visit: &LayerVisit,
        kcache: &Val,
        vcache: &Val,
    ) -> (Val, Val) {
        let la = c.layer_attn(visit.layer);
        let (ch, cw) = c.kv_row_dims(visit.layer);
        let slab = visit.kv_slab.expect("attention layer has a KV row");
        let d = la.head_dim;
        let nkv = la.n_kv;
        let seq = c.context_capacity;
        match self {
            AttnLayout::Single { .. } => {
                let kl = b.slice(kcache, &[(slab, slab + 1), (0, seq), (0, ch), (0, cw)]);
                let kl = b.reshape(&kl, vec![seq, nkv, d]);
                let vl = b.slice(vcache, &[(slab, slab + 1), (0, seq), (0, ch), (0, cw)]);
                let vl = b.reshape(&vl, vec![seq, nkv, d]);
                (kl, vl)
            }
            AttnLayout::Ragged { bsz, .. } => {
                let kl = b.slice(
                    kcache,
                    &[(0, *bsz), (slab, slab + 1), (0, seq), (0, ch), (0, cw)],
                );
                let kl = b.reshape(&kl, vec![*bsz, seq, nkv, d]);
                let vl = b.slice(
                    vcache,
                    &[(0, *bsz), (slab, slab + 1), (0, seq), (0, ch), (0, cw)],
                );
                let vl = b.reshape(&vl, vec![*bsz, seq, nkv, d]);
                (kl, vl)
            }
            // Prefill scores against the block it has just written; only a
            // KV-shared layer reads one back, in the `[Lp, nkv, d]` layout
            // the freshly projected block has.
            AttnLayout::Prefill { lp, past, .. } => {
                let kl = b.slice(kcache, &[(slab, slab + 1), (0, *lp), (0, ch), (0, cw)]);
                let kl = b.reshape(&kl, vec![*lp, nkv, d]);
                let vl = b.slice(vcache, &[(slab, slab + 1), (0, *lp), (0, ch), (0, cw)]);
                let vl = b.reshape(&vl, vec![*lp, nkv, d]);
                match past {
                    Some(past) => past.join(b, c, visit, &kl, &vl),
                    None => (kl, vl),
                }
            }
        }
    }

    /// The GQA scores `dot_general` in this kind's score shape (single / ragged
    /// reshape to `[.., nq, S]`; prefill keeps `[nkv, Lp, g, Lp]`), pre-scale.
    fn raw_scores(&self, b: &mut Builder, c: &Config, li: usize, q: &Val, kslab: &Val) -> Val {
        let la = c.layer_attn(li);
        let d = la.head_dim;
        let (nq, nkv, g) = (c.n_q, la.n_kv, c.layer_group(li));
        let seq = c.context_capacity;
        match self {
            AttnLayout::Single { .. } => {
                let q_r = b.reshape(q, vec![nkv, g, d]);
                let scores = b.dot_general(&q_r, kslab, &[0], &[1], &[2], &[2], vec![nkv, g, seq]);
                b.reshape(&scores, vec![nq, seq])
            }
            AttnLayout::Ragged { bsz, .. } => {
                let q_r = b.reshape(q, vec![*bsz, nkv, g, d]);
                let scores = b.dot_general(
                    &q_r,
                    kslab,
                    &[0, 1],
                    &[0, 2],
                    &[3],
                    &[3],
                    vec![*bsz, nkv, g, seq],
                );
                b.reshape(&scores, vec![*bsz, nq, seq])
            }
            // One row block per query head, `[nq, lp, 1, keys]`, for a mask that
            // is a `[lp, keys]` tensor: IREE fuses that addition into the score
            // matmul only without a group axis between the two, and repeating K
            // per head is cheaper than an extra pass over the scores.
            AttnLayout::Prefill {
                lp,
                past: Some(past),
                ..
            } if !past.splits_mask(c, li) => {
                let keys = kslab.ty.shape[0];
                let q3 = b.reshape(q, vec![*lp, nq, d]);
                let per_head = b.broadcast(kslab, &[0, 1, 3], vec![keys, nkv, g, d]);
                let per_head = b.reshape(&per_head, vec![keys, nq, d]);
                let scores =
                    b.dot_general(&q3, &per_head, &[1], &[1], &[2], &[2], vec![nq, *lp, keys]);
                b.reshape(&scores, vec![nq, *lp, 1, keys])
            }
            AttnLayout::Prefill { lp, .. } => {
                let q4 = b.reshape(q, vec![*lp, nkv, g, d]);
                let keys = kslab.ty.shape[0];
                b.dot_general(&q4, kslab, &[1], &[1], &[3], &[2], vec![nkv, *lp, g, keys])
            }
        }
    }

    /// Broadcast the additive key mask for layer `li` to the score shape and add
    /// it. A local (sliding-window) layer of a windowed config (Gemma2) selects
    /// `mask_local`; every global layer, and every non-windowed config, uses the
    /// causal `mask` (same handle, so the emitted op is byte-identical for them).
    /// See [`layer_mask`].
    fn add_mask(&self, b: &mut Builder, c: &Config, li: usize, scores: &Val) -> Val {
        let nq = c.n_q;
        let seq = c.context_capacity;
        match self {
            AttnLayout::Single {
                mask, mask_local, ..
            } => {
                let m = layer_mask(mask, mask_local, c, li);
                let mb = b.broadcast(m, &[1], vec![nq, seq]);
                b.add(scores, &mb)
            }
            AttnLayout::Ragged {
                bsz,
                mask,
                mask_local,
                ..
            } => {
                let m = layer_mask(mask, mask_local, c, li);
                let mb = b.broadcast(m, &[0, 2], vec![*bsz, nq, seq]);
                b.add(scores, &mb)
            }
            AttnLayout::Prefill {
                mask,
                mask_local,
                past,
                ..
            } => {
                let shape = scores.ty.shape.clone();
                let split = past
                    .as_ref()
                    .and_then(|past| past.split_mask(c, li, &shape));
                if let Some((causal, unwritten)) = split {
                    let scores = b.add(scores, causal);
                    let unwritten = b.broadcast(unwritten, &[3], shape);
                    return b.add(&scores, &unwritten);
                }
                let m = layer_mask(mask, mask_local, c, li);
                let mb = b.broadcast(m, &[1, 3], shape);
                b.add(scores, &mb)
            }
        }
    }

    /// The per-head sink logits `[n_q]` (issue #4198) broadcast to this kind's
    /// score shape without the key axis, the shape of the softmax row max.
    fn sink_logits(&self, b: &mut Builder, c: &Config, scores: &Val, sinks: &Val) -> Val {
        let nq = c.n_q;
        match self {
            AttnLayout::Single { .. } => sinks.clone(),
            AttnLayout::Ragged { bsz, .. } => b.broadcast(sinks, &[1], vec![*bsz, nq]),
            AttnLayout::Prefill { .. } => {
                let (blocks, lp, g) = (scores.ty.shape[0], scores.ty.shape[1], scores.ty.shape[2]);
                let per_group = b.reshape(sinks, vec![blocks, g]);
                b.broadcast(&per_group, &[0, 2], vec![blocks, lp, g])
            }
        }
    }

    /// The softmax reduction axis (the key axis) in this kind's score shape.
    fn score_axis(&self) -> usize {
        match self {
            AttnLayout::Single { .. } => 1,
            AttnLayout::Ragged { .. } => 2,
            AttnLayout::Prefill { .. } => 3,
        }
    }

    /// The attention-weighted V context in `[.., nq*d]`, ready for o_proj.
    fn context(&self, b: &mut Builder, c: &Config, li: usize, attn: &Val, vslab: &Val) -> Val {
        let la = c.layer_attn(li);
        let d = la.head_dim;
        let (nq, nkv, g) = (c.n_q, la.n_kv, c.layer_group(li));
        let seq = c.context_capacity;
        match self {
            AttnLayout::Single { .. } => {
                let attn_r = b.reshape(attn, vec![nkv, g, seq]);
                let o = b.dot_general(&attn_r, vslab, &[0], &[1], &[2], &[0], vec![nkv, g, d]);
                let o = b.reshape(&o, vec![nq, d]);
                b.reshape(&o, vec![nq * d])
            }
            AttnLayout::Ragged { bsz, .. } => {
                let attn_r = b.reshape(attn, vec![*bsz, nkv, g, seq]);
                let o = b.dot_general(
                    &attn_r,
                    vslab,
                    &[0, 1],
                    &[0, 2],
                    &[3],
                    &[1],
                    vec![*bsz, nkv, g, d],
                );
                let o = b.reshape(&o, vec![*bsz, nq, d]);
                b.reshape(&o, vec![*bsz, nq * d])
            }
            // Scores in one block per query head; see `raw_scores`.
            AttnLayout::Prefill { lp, .. } if attn.ty.shape[2] != g => {
                let attn = b.reshape(attn, vec![nkv, g, *lp, attn.ty.shape[3]]);
                let o = b.dot_general(&attn, vslab, &[0], &[1], &[3], &[0], vec![nkv, g, *lp, d]);
                let o = b.transpose(&o, &[2, 0, 1, 3]);
                b.reshape(&o, vec![*lp, nq * d])
            }
            AttnLayout::Prefill { lp, .. } => {
                let o = b.dot_general(attn, vslab, &[0], &[1], &[3], &[0], vec![nkv, *lp, g, d]);
                let o = b.transpose(&o, &[1, 0, 2, 3]);
                b.reshape(&o, vec![*lp, nq * d])
            }
        }
    }

    /// The output projection at this kind's activation rank, plus the optional
    /// `o_proj` bias (StarCoder2 `use_bias`, issue #498; a no-op for the Llama
    /// family, byte-identical). `bias` is `lw.wo_bias`, scaled for an mlx-lm
    /// Falcon-H1 conversion (#3806).
    fn o_proj(&self, b: &mut Builder, o: &Val, lw: &LayerW, bias: Option<&Val>) -> Val {
        let out = match self {
            AttnLayout::Single { .. } => {
                b.linear_proj(o, lw.wo.as_ref().expect("ordinary output projection"))
            }
            _ => b.linear_seq_proj(o, lw.wo.as_ref().expect("ordinary output projection")),
        };
        let out = match &lw.phi4_lora {
            Some(lora) => {
                let delta = self.modal_lora_delta(b, o, &lora.o);
                b.add(&out, &delta)
            }
            None => out,
        };
        self.add_bias(b, out, bias)
    }
}

/// Select the additive key mask for layer `li` (issue #495): the local
/// (sliding-window) mask on a local layer of a windowed config (Gemma2, even
/// layers per [`Config::is_sliding_layer`]), otherwise the global causal `mask`.
/// For a non-windowed config `mask_local` is `None` and `is_sliding_layer` is
/// always false, so this returns `mask` and the emitted broadcast is
/// byte-for-byte identical to before.
fn layer_mask<'a>(mask: &'a Val, mask_local: &'a Option<Val>, c: &Config, li: usize) -> &'a Val {
    if c.is_windowed_layer(li) {
        mask_local.as_ref().unwrap_or(mask)
    } else {
        mask
    }
}

/// Numerically-stable softmax over `axis` of `scores` (max-subtract, exp,
/// sum-divide). The keep-dims for the max/sum broadcasts are every axis but
/// `axis`, so one helper serves the single (`axis 1`), ragged (`axis 2`), and
/// prefill (`axis 3`) score ranks identically. Crate-visible: the `moe` module
/// (issue #500) reuses it for the router softmax over the expert axis.
pub(crate) fn attn_softmax(b: &mut Builder, k: &Consts, scores: &Val, axis: usize) -> Val {
    let shape = scores.ty.shape.clone();
    let keep: Vec<usize> = (0..shape.len()).filter(|&i| i != axis).collect();
    let m = b.reduce_max(scores, axis, &k.neg_inf);
    let m_b = b.broadcast(&m, &keep, shape.clone());
    let sh = b.subtract(scores, &m_b);
    let e = b.exponential(&sh);
    let s = b.reduce_add(&e, axis, &k.zero);
    let s_b = b.broadcast(&s, &keep, shape);
    b.divide(&e, &s_b)
}

/// Softmax over the key `axis` with learned sink logits (gpt-oss, issue
/// #4198): each row's sink `sink` (the score shape without `axis`) joins the
/// denominator as one more column, which is dropped before the value product,
/// so `p_j = exp(s_j - m) / (sum_k exp(s_k - m) + exp(sink - m))` with
/// `m = max(max_k s_k, sink)`. This is `softmax([scores, sink])[..., :-1]`, the
/// reference's concatenate-and-slice, without materializing the extra column.
pub(crate) fn attn_softmax_with_sinks(
    b: &mut Builder,
    k: &Consts,
    scores: &Val,
    axis: usize,
    sink: &Val,
) -> Val {
    let shape = scores.ty.shape.clone();
    let keep: Vec<usize> = (0..shape.len()).filter(|&i| i != axis).collect();
    let m = b.reduce_max(scores, axis, &k.neg_inf);
    let m = b.maximum(&m, sink);
    let m_b = b.broadcast(&m, &keep, shape.clone());
    let sh = b.subtract(scores, &m_b);
    let e = b.exponential(&sh);
    let s = b.reduce_add(&e, axis, &k.zero);
    let sink_sh = b.subtract(sink, &m);
    let sink_e = b.exponential(&sink_sh);
    let s = b.add(&s, &sink_e);
    let s_b = b.broadcast(&s, &keep, shape);
    b.divide(&e, &s_b)
}

/// The attention probabilities of one layer: the plain key softmax, or the
/// sink softmax when the layer carries sinks (issue #4198). Every graph kind
/// of the shared attention core reaches it through [`emit_attention`].
fn attention_probs(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    scores: &Val,
    sinks: Option<&Val>,
) -> Val {
    let axis = layout.score_axis();
    match sinks {
        Some(sinks) => {
            let sink = layout.sink_logits(b, c, scores, sinks);
            attn_softmax_with_sinks(b, k, scores, axis, &sink)
        }
        None => attn_softmax(b, k, scores, axis),
    }
}

/// Test access to the graph-head constants (issue #4198 sink and activation
/// checks).
#[cfg(test)]
pub(crate) fn consts_for_tests(b: &mut Builder, c: &Config) -> Consts {
    emit_consts(b, c)
}

/// The graph kind a [`attention_probs_for_tests`] call lays the scores out
/// for.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum ScoreLayoutForTests {
    /// `[n_q, S]`.
    Single,
    /// `[B, n_q, S]`.
    Ragged { bsz: usize },
    /// `[n_kv, Lp, g, Lp]`.
    Prefill { lp: usize },
}

/// [`attention_probs`] for one graph kind's score layout, with placeholder
/// tables (the sink path reads none of them).
#[cfg(test)]
pub(crate) fn attention_probs_for_tests(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    kind: ScoreLayoutForTests,
    scores: &Val,
    sinks: Option<&Val>,
) -> Val {
    let any = scores.clone();
    let layout = match kind {
        ScoreLayoutForTests::Single => AttnLayout::Single {
            adapter_mode: None,
            cos: any.clone(),
            sin: any.clone(),
            cos_local: None,
            sin_local: None,
            mask: any.clone(),
            mask_local: None,
            cache_len: any,
            qscale: None,
        },
        ScoreLayoutForTests::Ragged { bsz } => AttnLayout::Ragged {
            bsz,
            adapter_mode: None,
            cos: any.clone(),
            sin: any.clone(),
            cos_local: None,
            sin_local: None,
            mask: any.clone(),
            mask_local: None,
            pos: any,
            row_idx: Vec::new(),
            qscale: None,
        },
        ScoreLayoutForTests::Prefill { lp } => AttnLayout::Prefill {
            lp,
            adapter_mode: None,
            cos: any.clone(),
            sin: any.clone(),
            cos_local: None,
            sin_local: None,
            mask: any,
            mask_local: None,
            qscale: None,
            past: None,
        },
    };
    attention_probs(b, c, k, &layout, scores, sinks)
}

/// Scale the raw scores by the attention scale and, for Gemma2, soft-cap them,
/// both before the mask. The scalar scale broadcasts to whatever score shape the
/// layout produced and the soft-cap is elementwise, so this is shape-agnostic.
fn apply_scale_and_softcap(b: &mut Builder, c: &Config, k: &Consts, scores: Val) -> Val {
    let scale_b = b.broadcast(&k.scale, &[], scores.ty.shape.clone());
    let scores = b.multiply(&scores, &scale_b);
    match c.attn_logit_softcap {
        Some(cap) => softcap(b, &scores, cap),
        None => scores,
    }
}

/// Narrow a freshly written single-decode cache row to the cache global's
/// element type (issue #2886). The ordinary K/V path and the MLA latent/PE path
/// both write into the single-sequence decode global, so both go through here;
/// it is a no-op under `Precision::F32`, where the cache stays f32.
fn narrow_cache_row(b: &mut Builder, v: Val) -> Val {
    match b.precision().dot_elt() {
        Some(elt) => b.convert(&v, elt),
        None => v,
    }
}

fn mla_rms_norm(
    b: &mut Builder,
    x: &Val,
    weight: &Val,
    eps: &Val,
    rows: Option<usize>,
    width: usize,
) -> Val {
    let width_f = b.const_f32(width as f32);
    let zero = b.const_f32(0.0);
    let square = b.multiply(x, x);
    match rows {
        None => {
            let sum = b.reduce_add(&square, 0, &zero);
            let mean = b.divide(&sum, &width_f);
            let variance = b.add(&mean, eps);
            let scale = b.rsqrt(&variance);
            let scale = b.broadcast(&scale, &[], vec![width]);
            let normalized = b.multiply(x, &scale);
            b.multiply(&normalized, weight)
        }
        Some(rows) => {
            let sum = b.reduce_add(&square, 1, &zero);
            let width_f = b.broadcast(&width_f, &[], vec![rows]);
            let mean = b.divide(&sum, &width_f);
            let eps = b.broadcast(eps, &[], vec![rows]);
            let variance = b.add(&mean, &eps);
            let scale = b.rsqrt(&variance);
            let scale = b.broadcast(&scale, &[0], vec![rows, width]);
            let weight = b.broadcast(weight, &[1], vec![rows, width]);
            let normalized = b.multiply(x, &scale);
            b.multiply(&normalized, &weight)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_mla_attention(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    visit: &LayerVisit,
    x: &Val,
    layout: &AttnLayout,
    kcache: &mut Val,
    vcache: &mut Val,
) -> (Val, Val) {
    let m = c.mla.expect("MLA config");
    let mw = lw.mla.as_ref().expect("MLA layer weights");
    // The KV cache holds one slab per visit of an attention layer; a hybrid
    // model's MLA layer (Kimi-Linear) sits at its compact slab, not its block
    // index (issue #3354).
    let slab = visit.kv_slab.expect("an MLA layer has a KV cache row");
    let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
    // The latent norms take the reference's fixed eps unless it equals the
    // model eps, in which case the shared constant is reused (so a config
    // whose `rms_norm_eps` is already 1e-6 emits no second constant).
    let latent_eps = if m.fixed_latent_eps && c.eps != mlxcel_model_spec::mla::LATENT_NORM_EPS {
        b.const_f32(mlxcel_model_spec::mla::LATENT_NORM_EPS)
    } else {
        k.eps.clone()
    };
    let rows = match layout {
        AttnLayout::Single { .. } => None,
        AttnLayout::Ragged { bsz, .. } => Some(*bsz),
        AttnLayout::Prefill { lp, .. } => Some(*lp),
    };
    let q = if let Some(q_w) = mw.q.as_ref() {
        // A direct `[n_q*q_head_dim, hidden]` query projection (DeepSeek-V2-Lite,
        // Kimi-Linear).
        match rows {
            None => b.linear_proj(&hn, q_w),
            Some(_) => b.linear_seq_proj(&hn, q_w),
        }
    } else {
        let q_a = mw.q_a.as_ref().expect("MLA q-lora projection");
        let q_latent = match rows {
            None => b.linear_proj(&hn, q_a),
            Some(_) => b.linear_seq_proj(&hn, q_a),
        };
        let q_a_norm = mw.q_a_norm.as_ref().expect("MLA q-lora norm");
        let rank = m.q_lora_rank.expect("MLA q-lora rank");
        let q_latent = mla_rms_norm(b, &q_latent, q_a_norm, &latent_eps, rows, rank);
        let q_b = mw.q_b.as_ref().expect("MLA q-lora up projection");
        match rows {
            None => b.linear_proj(&q_latent, q_b),
            Some(_) => b.linear_seq_proj(&q_latent, q_b),
        }
    };
    let q = match rows {
        None => b.reshape(&q, vec![c.n_q, m.q_head_dim()]),
        Some(n) => b.reshape(&q, vec![n, c.n_q, m.q_head_dim()]),
    };
    let (q_nope, q_pe) = match rows {
        None => (
            b.slice(&q, &[(0, c.n_q), (0, m.qk_nope_head_dim)]),
            b.slice(&q, &[(0, c.n_q), (m.qk_nope_head_dim, m.q_head_dim())]),
        ),
        Some(n) => (
            b.slice(&q, &[(0, n), (0, c.n_q), (0, m.qk_nope_head_dim)]),
            b.slice(
                &q,
                &[(0, n), (0, c.n_q), (m.qk_nope_head_dim, m.q_head_dim())],
            ),
        ),
    };
    let kv = match rows {
        None => b.linear_proj(&hn, &mw.kv_a),
        Some(_) => b.linear_seq_proj(&hn, &mw.kv_a),
    };
    let (latent, k_pe) = match rows {
        None => (
            b.slice(&kv, &[(0, m.kv_lora_rank)]),
            b.slice(&kv, &[(m.kv_lora_rank, m.cache_dim())]),
        ),
        Some(n) => (
            b.slice(&kv, &[(0, n), (0, m.kv_lora_rank)]),
            b.slice(&kv, &[(0, n), (m.kv_lora_rank, m.cache_dim())]),
        ),
    };
    let latent = mla_rms_norm(b, &latent, &mw.kv_a_norm, &latent_eps, rows, m.kv_lora_rank);
    let (q_pe, k_pe) = match layout {
        AttnLayout::Single { cos, sin, .. } => {
            let q_pe = rotate(b, c, &q_pe, cos, sin, c.n_q, m.qk_rope_head_dim);
            let k_pe = b.reshape(&k_pe, vec![1, m.qk_rope_head_dim]);
            let k_pe = rotate(b, c, &k_pe, cos, sin, 1, m.qk_rope_head_dim);
            (q_pe, b.reshape(&k_pe, vec![m.qk_rope_head_dim]))
        }
        AttnLayout::Ragged { bsz, cos, sin, .. } => {
            let q_pe = rotate_seq(b, c, &q_pe, cos, sin, *bsz, c.n_q, m.qk_rope_head_dim);
            let k_pe = b.reshape(&k_pe, vec![*bsz, 1, m.qk_rope_head_dim]);
            let k_pe = rotate_seq(b, c, &k_pe, cos, sin, *bsz, 1, m.qk_rope_head_dim);
            (q_pe, b.reshape(&k_pe, vec![*bsz, m.qk_rope_head_dim]))
        }
        AttnLayout::Prefill { lp, cos, sin, .. } => {
            let q_pe = rotate_seq(b, c, &q_pe, cos, sin, *lp, c.n_q, m.qk_rope_head_dim);
            let k_pe = b.reshape(&k_pe, vec![*lp, 1, m.qk_rope_head_dim]);
            let k_pe = rotate_seq(b, c, &k_pe, cos, sin, *lp, 1, m.qk_rope_head_dim);
            (q_pe, b.reshape(&k_pe, vec![*lp, m.qk_rope_head_dim]))
        }
    };

    let cache_width = m.cache_dim();
    let (latent_slab, pe_slab) = match layout {
        AttnLayout::Single { cache_len, .. } => {
            // Issue #2886: the single-decode cache global is stored in the
            // contraction precision, so the row written here must be narrowed to
            // match it, the same way `write_read_kv` narrows the ordinary K/V row.
            let zeros_pe = b.broadcast(&k.zero, &[], vec![m.qk_rope_head_dim]);
            let latent_row = b.concatenate(&latent, &zeros_pe, 0);
            let zeros_latent = b.broadcast(&k.zero, &[], vec![m.kv_lora_rank]);
            let pe_row = b.concatenate(&zeros_latent, &k_pe, 0);
            let latent_update = b.reshape(&latent_row, vec![1, 1, 1, cache_width]);
            let latent_update = narrow_cache_row(b, latent_update);
            *kcache = b.dynamic_update_slice(
                kcache,
                &latent_update,
                &[&k.layer_idx[slab], cache_len, &k.c0, &k.c0],
            );
            let pe_update = b.reshape(&pe_row, vec![1, 1, 1, cache_width]);
            let pe_update = narrow_cache_row(b, pe_update);
            *vcache = b.dynamic_update_slice(
                vcache,
                &pe_update,
                &[&k.layer_idx[slab], cache_len, &k.c0, &k.c0],
            );
            let latent_slab = b.slice(
                kcache,
                &[
                    (slab, slab + 1),
                    (0, c.context_capacity),
                    (0, 1),
                    (0, m.kv_lora_rank),
                ],
            );
            let pe_slab = b.slice(
                vcache,
                &[
                    (slab, slab + 1),
                    (0, c.context_capacity),
                    (0, 1),
                    (m.kv_lora_rank, cache_width),
                ],
            );
            (
                b.reshape(&latent_slab, vec![c.context_capacity, m.kv_lora_rank]),
                b.reshape(&pe_slab, vec![c.context_capacity, m.qk_rope_head_dim]),
            )
        }
        AttnLayout::Ragged {
            bsz, pos, row_idx, ..
        } => {
            let zeros_pe = b.broadcast(&k.zero, &[], vec![*bsz, m.qk_rope_head_dim]);
            let latent_rows = b.concatenate(&latent, &zeros_pe, 1);
            let zeros_latent = b.broadcast(&k.zero, &[], vec![*bsz, m.kv_lora_rank]);
            let pe_rows = b.concatenate(&zeros_latent, &k_pe, 1);
            for (r, row) in row_idx.iter().enumerate().take(*bsz) {
                let pos_slice = b.slice(pos, &[(r, r + 1)]);
                let pos_r = b.reshape(&pos_slice, vec![]);
                let latent_row = b.slice(&latent_rows, &[(r, r + 1), (0, cache_width)]);
                let latent_update = b.reshape(&latent_row, vec![1, 1, 1, 1, cache_width]);
                *kcache = b.dynamic_update_slice(
                    kcache,
                    &latent_update,
                    &[row, &k.layer_idx[slab], &pos_r, &k.c0, &k.c0],
                );
                let pe_row = b.slice(&pe_rows, &[(r, r + 1), (0, cache_width)]);
                let pe_update = b.reshape(&pe_row, vec![1, 1, 1, 1, cache_width]);
                *vcache = b.dynamic_update_slice(
                    vcache,
                    &pe_update,
                    &[row, &k.layer_idx[slab], &pos_r, &k.c0, &k.c0],
                );
            }
            let latent_slab = b.slice(
                kcache,
                &[
                    (0, *bsz),
                    (slab, slab + 1),
                    (0, c.context_capacity),
                    (0, 1),
                    (0, m.kv_lora_rank),
                ],
            );
            let pe_slab = b.slice(
                vcache,
                &[
                    (0, *bsz),
                    (slab, slab + 1),
                    (0, c.context_capacity),
                    (0, 1),
                    (m.kv_lora_rank, cache_width),
                ],
            );
            (
                b.reshape(&latent_slab, vec![*bsz, c.context_capacity, m.kv_lora_rank]),
                b.reshape(&pe_slab, vec![*bsz, c.context_capacity, m.qk_rope_head_dim]),
            )
        }
        AttnLayout::Prefill { lp, .. } => {
            let zeros_pe = b.broadcast(&k.zero, &[], vec![*lp, m.qk_rope_head_dim]);
            let latent_rows = b.concatenate(&latent, &zeros_pe, 1);
            let zeros_latent = b.broadcast(&k.zero, &[], vec![*lp, m.kv_lora_rank]);
            let pe_rows = b.concatenate(&zeros_latent, &k_pe, 1);
            let latent_update = b.reshape(&latent_rows, vec![1, *lp, 1, cache_width]);
            *kcache = b.dynamic_update_slice(
                kcache,
                &latent_update,
                &[&k.layer_idx[slab], &k.c0, &k.c0, &k.c0],
            );
            let pe_update = b.reshape(&pe_rows, vec![1, *lp, 1, cache_width]);
            *vcache = b.dynamic_update_slice(
                vcache,
                &pe_update,
                &[&k.layer_idx[slab], &k.c0, &k.c0, &k.c0],
            );
            (latent.clone(), k_pe.clone())
        }
    };
    let sequence = match layout {
        AttnLayout::Single { .. } | AttnLayout::Ragged { .. } => c.context_capacity,
        AttnLayout::Prefill { lp, .. } => *lp,
    };
    let (key_factor, value_factor) = mla::latent_factors(b, c, mw);
    // A decode step can attend over the latent itself (issue #4251); prefill
    // always expands, where one expansion serves the whole prompt.
    let absorb = m.absorb_decode && !matches!(layout, AttnLayout::Prefill { .. });
    let expanded = if absorb {
        None
    } else {
        let keys = mla::expand(b, &latent_slab, &key_factor);
        let values = mla::expand(b, &latent_slab, &value_factor);
        Some((keys, values))
    };
    let scores = match (&expanded, layout) {
        (None, _) => {
            mla::absorbed_scores(b, &key_factor, (&q_nope, &q_pe), (&latent_slab, &pe_slab))
        }
        (Some((keys, _)), AttnLayout::Single { .. }) => {
            let keys = b.transpose(keys, &[1, 0, 2]);
            let nope = b.dot_general(
                &q_nope,
                &keys,
                &[0],
                &[0],
                &[1],
                &[2],
                vec![c.n_q, sequence],
            );
            let pe = b.transpose(&pe_slab, &[1, 0]);
            let rotary = b.dot_general(&q_pe, &pe, &[], &[], &[1], &[0], vec![c.n_q, sequence]);
            b.add(&nope, &rotary)
        }
        (Some((keys, _)), AttnLayout::Ragged { bsz, .. }) => {
            let keys = b.transpose(keys, &[0, 2, 1, 3]);
            let q_nope = b.reshape(&q_nope, vec![*bsz, c.n_q, 1, m.qk_nope_head_dim]);
            let nope = b.dot_general(
                &q_nope,
                &keys,
                &[0, 1],
                &[0, 1],
                &[3],
                &[3],
                vec![*bsz, c.n_q, 1, sequence],
            );
            let nope = b.reshape(&nope, vec![*bsz, c.n_q, sequence]);
            let pe = b.transpose(&pe_slab, &[0, 2, 1]);
            let q_pe = b.reshape(&q_pe, vec![*bsz, c.n_q, 1, m.qk_rope_head_dim]);
            let pe = b.broadcast(
                &pe,
                &[0, 2, 3],
                vec![*bsz, c.n_q, m.qk_rope_head_dim, sequence],
            );
            let rotary = b.dot_general(
                &q_pe,
                &pe,
                &[0, 1],
                &[0, 1],
                &[3],
                &[2],
                vec![*bsz, c.n_q, 1, sequence],
            );
            let rotary = b.reshape(&rotary, vec![*bsz, c.n_q, sequence]);
            b.add(&nope, &rotary)
        }
        (Some((keys, _)), AttnLayout::Prefill { lp, .. }) => {
            let q_nope = b.transpose(&q_nope, &[1, 0, 2]);
            let keys = b.transpose(keys, &[1, 0, 2]);
            let nope = b.dot_general(
                &q_nope,
                &keys,
                &[0],
                &[0],
                &[2],
                &[2],
                vec![c.n_q, *lp, *lp],
            );
            let q_pe = b.transpose(&q_pe, &[1, 0, 2]);
            let pe = b.transpose(&pe_slab, &[1, 0]);
            let rotary = b.dot_general(&q_pe, &pe, &[], &[], &[2], &[0], vec![c.n_q, *lp, *lp]);
            let scores = b.add(&nope, &rotary);
            b.reshape(&scores, vec![c.n_q, *lp, 1, *lp])
        }
    };
    let scores = apply_scale_and_softcap(b, c, k, scores);
    let scores = layout.add_mask(b, c, visit.layer, &scores);
    let attention = attn_softmax(b, k, &scores, layout.score_axis());
    let context = match (&expanded, layout) {
        (None, _) => {
            let context = mla::absorbed_context(b, &value_factor, &attention, &latent_slab);
            let width = c.n_q * m.v_head_dim;
            match rows {
                None => b.reshape(&context, vec![width]),
                Some(rows) => b.reshape(&context, vec![rows, width]),
            }
        }
        (Some((_, values)), AttnLayout::Single { .. }) => {
            let values = b.transpose(values, &[1, 0, 2]);
            let context = b.dot_general(
                &attention,
                &values,
                &[0],
                &[0],
                &[1],
                &[1],
                vec![c.n_q, m.v_head_dim],
            );
            b.reshape(&context, vec![c.n_q * m.v_head_dim])
        }
        (Some((_, values)), AttnLayout::Ragged { bsz, .. }) => {
            let values = b.transpose(values, &[0, 2, 1, 3]);
            let context = b.dot_general(
                &attention,
                &values,
                &[0, 1],
                &[0, 1],
                &[2],
                &[2],
                vec![*bsz, c.n_q, m.v_head_dim],
            );
            b.reshape(&context, vec![*bsz, c.n_q * m.v_head_dim])
        }
        (Some((_, values)), AttnLayout::Prefill { lp, .. }) => {
            let attention = b.reshape(&attention, vec![c.n_q, *lp, *lp]);
            let values = b.transpose(values, &[1, 0, 2]);
            let context = b.dot_general(
                &attention,
                &values,
                &[0],
                &[0],
                &[2],
                &[1],
                vec![c.n_q, *lp, m.v_head_dim],
            );
            let context = b.transpose(&context, &[1, 0, 2]);
            b.reshape(&context, vec![*lp, c.n_q * m.v_head_dim])
        }
    };
    let output = match layout {
        AttnLayout::Single { .. } => b.linear_proj(&context, &mw.o),
        _ => b.linear_seq_proj(&context, &mw.o),
    };
    let output = post_attn_norm(b, c, k, layout, output, lw);
    (hn, output)
}

/// The input RMSNorm applied at a layout's rank: the Gemma `(1 + w)` weight offset
/// (a no-op handle-copy for the non-Gemma families) followed by the layout's
/// rank-appropriate norm. The OLMo2/3 reordered post-norm has NO input norm
/// (`w_raw` is `None`), so the attention projects the raw residual unchanged.
/// OLMo's norms are there but have no weight (`Config::norm_weightless`).
fn arch_norm(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    x: &Val,
    w_raw: &Option<Val>,
    bias: Option<&Val>,
) -> Val {
    let weightless = c.norm_weightless && c.has_input_norm();
    if w_raw.is_none() && !weightless {
        return x.clone();
    }
    let w = scale_norm_w(b, w_raw, c, k);
    layout.norm(b, c, k, x, w.as_ref(), bias)
}

/// The post-attention RMSNorm on the attention output before the residual, for the
/// families that have one (`post_attention_layernorm` in Gemma2/3 and OLMo2/3),
/// applied at the layout's rank. A no-op (handle copy) for the plain pre-norm
/// families (Llama / Qwen2/3 / Gemma1 / SmolLM3), which have no such norm.
fn post_attn_norm(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    attn_out: Val,
    lw: &LayerW,
) -> Val {
    if c.has_post_attn_norm() {
        let w = scale_norm_w(b, &lw.post_ln, c, k);
        layout.norm(b, c, k, &attn_out, w.as_ref(), None)
    } else {
        attn_out
    }
}

/// The query scale of Llama 4 (#4201) and Ministral 3 (#4282) at each of
/// `pos`'s positions, f32 of `pos`'s shape: `log1p(floor((pos +
/// position_offset) / floor_scale)) * attn_scale + 1`. The floor is the i32
/// quotient (positions are non-negative);
/// [`mlxcel_model_spec::llama4::query_scale`] is the scalar reference. `None`
/// without `Config::attn_temperature` or a KV cache.
pub(crate) fn temperature_qscale(
    b: &mut Builder,
    c: &Config,
    pos: &Val,
    has_kv: bool,
) -> Option<Val> {
    let t = c.attn_temperature.filter(|_| has_kv)?;
    let shape = pos.ty.shape.clone();
    let shifted = if t.position_offset == 0 {
        pos.clone()
    } else {
        let offset = b.const_i32(t.position_offset as i32);
        let offset = b.broadcast(&offset, &[], shape.clone());
        b.add(pos, &offset)
    };
    let floor_scale = b.const_i32(t.floor_scale as i32);
    let floor_scale = b.broadcast(&floor_scale, &[], shape.clone());
    let steps = b.divide(&shifted, &floor_scale);
    let steps = b.convert(&steps, "f32");
    let log = b.log_plus_one(&steps);
    let attn_scale = b.const_f32(t.attn_scale);
    let attn_scale = b.broadcast(&attn_scale, &[], shape.clone());
    let scaled = b.multiply(&log, &attn_scale);
    let onef = b.const_f32(1.0);
    let onef = b.broadcast(&onef, &[], shape);
    Some(b.add(&scaled, &onef))
}

/// Emit one layer's attention block for graph kind `layout`, returning both the
/// shared normed input `hn` (`input_layernorm(x)`, which a parallel-block arch
/// feeds to the MLP too) and `attn_out` (the o_proj output after any post-attn
/// norm), WITHOUT the residual add: the caller ([`emit_transformer_layer`]) owns
/// the residual, so it can combine the attention and MLP outputs sequentially or
/// in parallel. The op sequence (input norm + bias, q/k/v projection + bias, q/k
/// norm, RoPE, KV write/read, GQA scores, scale, soft-cap, mask, softmax, context,
/// o_proj + bias, post-attn norm) is the architecture surface a new dense family
/// customizes once; `layout` supplies the per-graph-kind ranks, cache indexing, and
/// dot shapes. For the Llama family this emits the exact op sequence the paths
/// inlined (the caller's `add(x, attn_out)` lands at the same point), byte-identical.
#[allow(clippy::too_many_arguments)]
fn emit_attention(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    visit: &LayerVisit,
    x: &Val,
    layout: &AttnLayout,
    kcache: &mut Val,
    vcache: &mut Val,
) -> (Val, Val) {
    let li = visit.layer;
    if c.mla.is_some() {
        return emit_mla_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
    }
    if c.kv_source(li).is_some() {
        return kv_share::emit_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
    }
    let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
    let attn_in = c
        .falcon_h1
        .as_ref()
        .map_or_else(|| hn.clone(), |f| super::ssm::scale(b, &hn, f.attention_in));
    // An mlx-lm Falcon-H1 conversion's `v_proj` lacks `attention_in` (#3806):
    // project `W_v x` without its bias, scale it, then add `b_v`.
    let value_in = c.falcon_h1.as_ref().map_or(1.0, |f| f.mlx_gaps.value_in);
    let v_bias = if value_in == 1.0 { lw.bv.clone() } else { None };
    let la = c.layer_attn(li);
    let (q, kk, vv, q_gate) = layout.project_qkv(b, c, &la, &attn_in, lw, &v_bias);
    // Gemma 4 `v_norm` (#4199): a weightless RMSNorm over each value head,
    // applied to what the cache stores.
    let vv = if c.value_norm {
        last_axis_rms(b, &vv, k)
    } else {
        vv
    };
    let kk = c
        .falcon_h1
        .as_ref()
        .map_or_else(|| kk.clone(), |f| super::ssm::scale(b, &kk, f.key));
    let vv = super::falcon_h1_config::apply_owed_value_in(b, vv, lw.bv.as_ref(), value_in);
    // q/k-norm hook (issue #494): Qwen3 / Gemma3 norm each head over head_dim,
    // OLMo2/3 norm the whole flat projection; both before RoPE, applied once here so
    // they reach the single / ragged / prefill paths together. A config without
    // `qk_norm` emits nothing, so every existing graph is unchanged.
    // HunYuan dense norms after the rotation instead (`qk_norm_after_rope`).
    let (q, kk) = if c.qk_norm_after_rope {
        (q, kk)
    } else {
        apply_qk_norm(b, c, k, lw, li, q, kk)
    };
    // RoPE, unless this layer skips it: a SmolLM3 NoPE-masked layer, or a Cohere2
    // full-attention (rope_on_sliding_only) layer. On the layer's own RoPE base
    // (dual-RoPE local/global for Gemma3 / OLMo3), with the arch's rotation
    // convention and width (interleaved / partial for Cohere / StableLM).
    let (q, kk) = if c.layer_uses_rope(li) {
        layout.rope_qk(b, c, li, &q, &kk)
    } else {
        (q, kk)
    };
    // The normed key is what the cache stores, as in the MLX model.
    let (q, kk) = if c.qk_norm_after_rope {
        apply_qk_norm(b, c, k, lw, li, q, kk)
    } else {
        (q, kk)
    };
    // The position-dependent query scale after RoPE: Llama 4 on its NoPE
    // layers (#4201), Ministral 3 on every layer (#4282).
    let q = match layout.qscale() {
        Some(scale) if c.layer_scales_query(li) => {
            let lead: Vec<usize> = (0..scale.ty.shape.len()).collect();
            let scale = b.broadcast(scale, &lead, q.ty.shape.clone());
            b.multiply(&q, &scale)
        }
        _ => q,
    };
    let (kslab, vslab) = layout.write_read_kv(b, k, c, visit, &kk, &vv, kcache, vcache);
    let scores = layout.raw_scores(b, c, li, &q, &kslab);
    let scores = apply_scale_and_softcap(b, c, k, scores);
    let scores = layout.add_mask(b, c, li, &scores);
    let attn = attention_probs(b, c, k, layout, &scores, lw.sinks.as_ref());
    let o = layout.context(b, c, li, &attn, &vslab);
    // Qwen3-Next / Qwen3.5 output gate: multiply the attention output by
    // `sigmoid(gate)` before `o_proj` (issue #3353).
    let o = match &q_gate {
        Some(gate) => {
            let gate = b.reshape(gate, o.ty.shape.clone());
            let gate = moe::sigmoid(b, k, &gate);
            b.multiply(&o, &gate)
        }
        None => o,
    };
    // An mlx-lm Falcon-H1 conversion's `o_proj` bias lacks `attention_out` (#3806).
    let o_bias = match &c.falcon_h1 {
        Some(f) => super::falcon_h1_config::owed_bias(
            b,
            lw.wo_bias.as_ref(),
            f.mlx_gaps.attention_out_bias,
        ),
        None => lw.wo_bias.clone(),
    };
    let attn_out = layout.o_proj(b, &o, lw, o_bias.as_ref());
    let attn_out = post_attn_norm(b, c, k, layout, attn_out, lw);
    let attn_out = c.falcon_h1.as_ref().map_or_else(
        || attn_out.clone(),
        |f| super::ssm::scale(b, &attn_out, f.attention_out),
    );
    (hn, attn_out)
}

/// Emit one complete transformer layer (attention + MLP) for graph kind `layout`,
/// returning the residual stream after the layer. Sequential (Llama family, the
/// two-residual pre-norm block, with the optional Granite / MiniCPM per-residual
/// multiplier) or parallel (Cohere/Cohere2: `x + attn(ln(x)) + mlp(ln(x))`, one
/// shared norm and a single residual). Shared by the single-token decode, ragged
/// decode, and prefill graphs so a family's block structure is authored once and
/// reaches all three. For the Llama family this emits the exact op sequence each
/// path inlined.
///
/// The layer's mixer comes from `c.layer_mixer(li)` (issue #3338): an attention
/// layer runs the block below and writes the KV cache; a recurrent layer runs
/// [`recurrent::emit_recurrent_block`] and advances its row of `state` instead.
///
/// `visit` is one execution of the layer (issue #4280). `lw` and every lookup
/// by `li` belong to the layer, the KV slab and the state row to the visit.
#[allow(clippy::too_many_arguments)]
fn emit_transformer_layer(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    visit: &LayerVisit,
    x: &Val,
    layout: &AttnLayout,
    kcache: &mut Val,
    vcache: &mut Val,
    state: &mut RecurrentLayers,
    ple: Option<&Val>,
) -> Val {
    let li = visit.layer;
    if c.is_ffn_free_ssm_layer(li) {
        return recurrent::emit_recurrent_block(b, c, k, lw, visit, x, layout, state);
    }
    if c.layer_mixer(li) == super::config::MixerKind::Rwkv7 {
        // RWKV7 owns both its time mix and its token-shifted channel mix.
        return rwkv7::emit_block(b, c, lw, visit, x, layout, state);
    }
    if matches!(
        c.layer_mixer(li),
        super::config::MixerKind::Mamba2
            | super::config::MixerKind::Mamba1
            | super::config::MixerKind::RgLru
            | super::config::MixerKind::GatedDelta
            | super::config::MixerKind::ShortConv
    ) {
        // Jamba / RecurrentGemma / Qwen3-Next / Qwen3.5 / LFM2 /
        // GraniteMoeHybrid: `x + mixer(norm(x))`, then a separately normed
        // dense or MoE FFN. GraniteMoeHybrid scales both residual branches by
        // its `residual_multiplier`; every other family has none, so
        // `scale_residual` emits nothing for it.
        let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
        let mixed = recurrent::emit_recurrent_mixer(b, c, k, lw, visit, &hn, layout, state);
        let mixed = scale_residual(b, c, mixed);
        let x1 = b.add(x, &mixed);
        let hn2 = mlp_pre_norm(b, c, k, layout, &x1, lw);
        let down = emit_ffn_body(b, c, k, layout, &x1, &hn2, lw, li);
        let down = scale_residual(b, c, down);
        return b.add(&x1, &down);
    }
    if c.layer_mixer(li) == super::config::MixerKind::Plamo2Mamba {
        return plamo2::emit_mamba_block(b, c, k, lw, visit, x, layout, state);
    }
    if c.layer_mixer(li) == super::config::MixerKind::Kda {
        // Kimi-Linear KDA layer: `x + mixer(norm(x))`, then a separately normed
        // (dense or MoE) FFN, exactly like the Jamba Mamba branch above.
        let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
        let mixed = kimi::emit_kda_mixer(b, c, k, lw, visit, &hn, layout, state);
        let x1 = b.add(x, &mixed);
        let hn2 = mlp_pre_norm(b, c, k, layout, &x1, lw);
        let down = emit_ffn_body(b, c, k, layout, &x1, &hn2, lw, li);
        return b.add(&x1, &down);
    }
    if c.layer_mixer(li) == super::config::MixerKind::ParallelMamba2Attention {
        let (hn, attn) = emit_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
        let ssm = recurrent::emit_recurrent_mixer(b, c, k, lw, visit, &hn, layout, state);
        let mixed = b.add(&ssm, &attn);
        let x1 = b.add(x, &mixed);
        let hn2 = mlp_pre_norm(b, c, k, layout, &x1, lw);
        let down = emit_ffn_body(b, c, k, layout, &x1, &hn2, lw, li);
        return b.add(&x1, &down);
    }
    if c.layer_mixer(li) == super::config::MixerKind::None {
        let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
        let out = emit_ffn_body(b, c, k, layout, x, &hn, lw, li);
        return b.add(x, &out);
    }
    if !c.layer_has_ffn(li) {
        let (_, out) = emit_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
        return b.add(x, &out);
    }
    if c.parallel_block {
        // Parallel: attention and MLP both read the one input_layernorm output;
        // their results are summed into a single residual (Cohere/Cohere2).
        let (hn, attn_out) = emit_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
        let mlp_out = emit_ffn_body(b, c, k, layout, x, &hn, lw, li);
        let s1 = b.add(x, &attn_out);
        b.add(&s1, &mlp_out)
    } else {
        // Sequential: attention residual, then a re-normed MLP residual, each
        // optionally scaled by the arch's residual multiplier (Granite / MiniCPM).
        let (_, attn_out) = emit_attention(b, c, k, lw, visit, x, layout, kcache, vcache);
        let attn_out = scale_residual(b, c, attn_out);
        let x1 = b.add(x, &attn_out);
        let hn2 = mlp_pre_norm(b, c, k, layout, &x1, lw);
        let down = emit_ffn_body(b, c, k, layout, &x1, &hn2, lw, li);
        let down = scale_residual(b, c, down);
        let out = b.add(&x1, &down);
        // Gemma 4 E2B / E4B gate the layer's slice of the per-layer input
        // embeddings into the stream here, after the FFN residual and
        // before the layer scalar (#4234).
        let out = match (&lw.ple, ple) {
            (Some(weights), Some(dense)) => {
                ple_core::emit_layer_gate(b, c, k, weights, dense, li, &out)
            }
            _ => out,
        };
        // Gemma 4 multiplies the whole layer output, residual included, by
        // its learned scalar (#4199).
        match &lw.layer_scalar {
            Some(scalar) => {
                let scalar = b.reshape(scalar, vec![]);
                let scalar = b.broadcast(&scalar, &[], out.ty.shape.clone());
                b.multiply(&out, &scalar)
            }
            None => out,
        }
    }
}

/// The final norm (and its LayerNorm bias) at this graph kind's rank. It runs
/// after the last layer and, when a loop asks for it, between two passes
/// ([`LayerVisit::norm_after`]).
fn emit_final_norm(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    layout: &AttnLayout,
    x: &Val,
    w: &Option<Val>,
    bias: &Option<Val>,
) -> Val {
    let w = scale_norm_w(b, w, c, k);
    layout.norm(b, c, k, x, w.as_ref(), bias.as_ref())
}

/// Emit the complete decode_step module text. With `sample`, the graph ends in
/// an on-device argmax and returns the next token id (`tensor<i32>`, the Phase
/// 2b pattern); otherwise it returns the raw `[V]` logits.
pub fn emit_decode(c: &Config, sample: bool) -> String {
    emit_decode_with(c, sample, precision_from_env())
}

pub fn emit_decode_with(c: &Config, sample: bool, precision: Precision) -> String {
    emit_decode_with_native(c, sample, precision, None)
}

#[cfg(feature = "test-support")]
thread_local! {
    /// Per-thread override for [`decode_scalar_abi_enabled`] (issue #3060). The
    /// device gate loads one engine from a scalar-ABI artifact and one from the
    /// legacy buffer-view artifact in the same process and compares the token
    /// streams; a thread-local keeps the two compilations independent, because a
    /// test thread performs both `load` calls sequentially.
    static DECODE_SCALAR_ABI_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Issue #3060: enable (or reset, `None`) the single-sequence decode scalar-ABI
/// override on the current thread. Test support only.
#[cfg(feature = "test-support")]
pub(crate) fn set_decode_scalar_abi_for_thread(enabled: Option<bool>) {
    DECODE_SCALAR_ABI_OVERRIDE.with(|value| value.set(enabled));
}

/// Issue #3060: whether the single-sequence decode emits its token, position and
/// cache_len arguments as ABI-level `i32` scalars. On by default; the
/// `test-support` thread-local override lets the device gate compile the legacy
/// buffer-view signature too, so the shim's no-marker fallback stays covered.
fn decode_scalar_abi_enabled() -> bool {
    #[cfg(feature = "test-support")]
    {
        DECODE_SCALAR_ABI_OVERRIDE
            .with(std::cell::Cell::get)
            .unwrap_or(true)
    }
    #[cfg(not(feature = "test-support"))]
    {
        true
    }
}

/// The single-sequence decode key masks: the global causal mask (keys
/// `s <= cache_len`, additive 0 / -1e30, shape `[S]`) and, for a windowed
/// config, the local mask.
pub(crate) fn decode_key_masks(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    cache_len: &Val,
    seq: usize,
) -> (Val, Option<Val>) {
    let ii = b.iota(seq);
    let clen_b = b.broadcast(cache_len, &[], vec![seq]);
    let valid = b.compare("LE", &ii, &clen_b, "SIGNED");
    let zeros_s = b.broadcast(&k.zero, &[], vec![seq]);
    let negs_s = b.broadcast(&k.neg_big, &[], vec![seq]);
    let kmask = b.select(&valid, &zeros_s, &negs_s);
    // Gemma2 local (sliding-window) mask (issue #495): a local layer additionally
    // drops keys older than the window, keeping key s iff `cache_len - s < W`. The
    // global `kmask` already encodes causality, so anding the window in is one more
    // `select`: within-window -> keep `kmask`, else force -1e30. Built once and
    // reused by every local layer; emitted only for a config with a window
    // (Gemma2), so Llama / Qwen2 stay byte-identical. When `W >= context_capacity`
    // the predicate is always true, so it is a value
    // no-op, which is why short-context Gemma2 output is unchanged.
    let kmask_local = windowed_mask(b, c, &clen_b, &ii, &kmask, &negs_s);
    (kmask, kmask_local)
}

/// The ragged decode's per-row `[B, S]` key masks: key `s` is valid for row
/// `b` iff `s <= cache_len[b]`, and the windowed layers' mask on top.
pub(crate) fn ragged_key_masks(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    cache_len: &Val,
    bsz: usize,
    seq: usize,
) -> (Val, Option<Val>) {
    let ii = b.iota(seq); // [S]
    let ii_b = b.broadcast(&ii, &[1], vec![bsz, seq]); // entry[b,s] = s
    let clen_b = b.broadcast(cache_len, &[0], vec![bsz, seq]); // entry[b,s] = cache_len[b]
    let valid = b.compare("LE", &ii_b, &clen_b, "SIGNED");
    let zeros = b.broadcast(&k.zero, &[], vec![bsz, seq]);
    let negs = b.broadcast(&k.neg_big, &[], vec![bsz, seq]);
    let kmask = b.select(&valid, &zeros, &negs); // [B, S]
    // Gemma2 local (sliding-window) mask (issue #495), per row: keep key s for
    // row b iff `cache_len[b] - s < W`. And it into the causal `kmask` with one
    // more `select`. Emitted only for a windowed config (Gemma2); reused by
    // every local layer. No-op on the value when `W >= context_capacity`
    // (short-context parity).
    let kmask_local = windowed_mask(b, c, &clen_b, &ii_b, &kmask, &negs);
    (kmask, kmask_local)
}

/// A token prefill's `[Lp, Lp]` masks: query `i` attends key `j` iff
/// `j <= i`, and the windowed layers' mask on top (prefill positions are
/// `0..Lp`, so the buffer index is the position).
pub(crate) fn token_prefill_masks(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lp: usize,
) -> (Val, Option<Val>) {
    // causal mask [Lp, Lp]: query i attends key j iff j <= i -> additive 0/-1e30
    let irow = b.iota(lp);
    let row = b.broadcast(&irow, &[0], vec![lp, lp]); // entry[i,j] = i
    let jcol = b.iota(lp);
    let col = b.broadcast(&jcol, &[1], vec![lp, lp]); // entry[i,j] = j
    causal_masks(b, c, k, &row, &col)
}

/// The causal and windowed prefill masks for the query positions `row` and the
/// key positions `col`, both broadcast to the `[queries, keys]` mask shape.
fn causal_masks(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    row: &Val,
    col: &Val,
) -> (Val, Option<Val>) {
    let (cmask, negs) = causal_mask(b, k, row, col); // [queries, keys]
    // Gemma2 local (sliding-window) mask (issue #495): a local layer keeps key j
    // for query i iff `i - j < W`. And it into the causal `cmask` with one
    // more `select`. Emitted only for a windowed config; reused by every
    // windowed layer. No-op on the value when `W >= Lp`, so a short-prompt
    // Gemma2 prefill is unchanged.
    let cmask_local = windowed_mask(b, c, row, col, &cmask, &negs);
    (cmask, cmask_local)
}

/// `0` where `col <= row`, `neg_big` elsewhere, and the all-`neg_big` tensor.
fn causal_mask(b: &mut Builder, k: &Consts, row: &Val, col: &Val) -> (Val, Val) {
    let shape = row.ty.shape.clone();
    let le = b.compare("LE", col, row, "SIGNED"); // j <= i
    let zeros = b.broadcast(&k.zero, &[], shape.clone());
    let negs = b.broadcast(&k.neg_big, &[], shape);
    (b.select(&le, &zeros, &negs), negs)
}

/// The windowed layers' key mask over the base (causal) `mask`, for query
/// positions `q_pos` and key positions `key_pos` broadcast to the mask's
/// shape. A sliding window keeps key `s` iff `q - s < W` (Gemma2 #495, in
/// its original op order); a Llama 4 chunk (#4201) keeps it iff
/// `s / C == q / C`. `None` when no layer is windowed.
fn windowed_mask(
    b: &mut Builder,
    c: &Config,
    q_pos: &Val,
    key_pos: &Val,
    mask: &Val,
    negs: &Val,
) -> Option<Val> {
    let within = match c.attn_window()? {
        AttnWindow::Sliding(w) => {
            let wc = b.const_i32(w as i32);
            let wb = b.broadcast(&wc, &[], q_pos.ty.shape.clone());
            let age = b.subtract(q_pos, key_pos); // q - s
            b.compare("LT", &age, &wb, "SIGNED")
        }
        AttnWindow::Chunked(chunk) => {
            let cc = b.const_i32(chunk as i32);
            let cb = b.broadcast(&cc, &[], q_pos.ty.shape.clone());
            let q_chunk = b.divide(q_pos, &cb);
            let key_chunk = b.divide(key_pos, &cb);
            b.compare("EQ", &key_chunk, &q_chunk, "SIGNED")
        }
    };
    Some(b.select(&within, mask, negs))
}

/// Emit the single-sequence decode graph, optionally with the native packed
/// projection dispatch (issue #2889).
///
/// `native` carries the target alias and the `hal.executable.source` block that
/// embeds the compiled kernel (an HSACO on hip, PTX on cuda since issue
/// #2905); the projections then stay packed and the
/// graph calls `@custom_qmv::@qmv4_kernel` instead of dequantizing weights.
pub fn emit_decode_with_native(
    c: &Config,
    sample: bool,
    precision: Precision,
    native: Option<(&str, &str)>,
) -> String {
    emit_decode_impl(c, sample, precision, native, decode_scalar_abi_enabled())
}

/// The single-sequence logits decode with rank-0 tensor `token`, `pos` and
/// `cache_len` arguments (the pre-#3060 buffer-view ABI), which a single-entry
/// auxiliary module can call. The SSM model check (issue #3338) drives the
/// Mamba2 decode step this way.
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
pub(crate) fn emit_decode_buffer_abi(c: &Config, precision: Precision) -> String {
    emit_decode_impl(c, false, precision, None, false)
}

fn emit_decode_impl(
    c: &Config,
    sample: bool,
    precision: Precision,
    native: Option<(&str, &str)>,
    scalar_abi: bool,
) -> String {
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout)
        .with_native_proj(native.is_some());
    // Issue #3060: the 1-D decode passes its three scalars in the VM call.
    // M-RoPE keeps the tensor position and therefore the buffer-argument ABI
    // (documented residual staging); the probe stays on/off for the whole step.
    let scalar_abi = !c.uses_mrope() && scalar_abi;
    let (mut decls, mut a) = build_arg_schema(&mut b, c, scalar_abi);
    // The KV cache lives in two module globals instead of the argument list
    // (issue #3043). The step still emits exactly the same ops, but the cache
    // is updated in place in the persistent global buffer, so IREE no longer
    // copies the 16 MB input cache into a fresh 16 MB output cache on every
    // step (32 MB of device traffic and two `stream.cmd.copy` ops per step).
    // `kv_import` seeds the globals from the prefill result once per request;
    // there is no per-step cache hand-off through the ABI at all.
    //
    // The cache is stored in the contraction precision (issue #2886). The
    // decode dot_generals otherwise read the cache through a `stablehlo.convert`
    // to f16/bf16, which IREE materializes as part of the batched score and
    // context operand's layout transpose. Storing the cache already narrowed
    // keeps the matmul operands bit-identical (the same f32 value rounded once
    // instead of once per read) and turns that dispatch from an f32-to-f16
    // convert-and-transpose into an f16-only transpose of half the bytes: about
    // 3.9 us against 5.8 us per layer and projection on gfx1151, with the
    // measured step 5.05 ms to 4.90 ms. `kv_import` still takes the f32 prefill
    // result and converts it once per request.
    decls.truncate(decls.len() - 2);
    let cache_elt = b.precision().dot_elt().unwrap_or("f32");
    let cache_ty = Ty::new(
        vec![
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ],
        cache_elt,
    );
    // An attention-free model (issue #3338) has no KV cache at all: no globals,
    // no `kv_import`, and no cache argument.
    let has_kv = c.has_kv_cache();
    if has_kv {
        a.kcache = b.global_load("kcache", cache_ty.clone());
        a.vcache = b.global_load("vcache", cache_ty.clone());
    }
    // Recurrent state lives in one module global per state tensor, seeded by
    // `@state_import` once per request, like the KV cache (issue #3338).
    let state_in = recurrent::load_state_globals(&mut b, c);
    let mut state = RecurrentLayers::split(&mut b, c, &state_in, None);
    let k = emit_consts(&mut b, c);

    let h = c.hidden;
    let seq = c.context_capacity;
    // RoPE cos/sin vectors span the rotary width (`head_dim` for a full-rope arch,
    // the smaller `rotary_dim` for partial RoPE; equal for the Llama family).
    let rot = c.rope_table_width(RopeTableId::Global);
    let rot_local = c.rope_table_width(RopeTableId::Local);

    // --- head: embed gather, rope vectors, decode key mask ---
    let emb_row = b.dynamic_slice(&a.embed, &[&a.token, &k.c0], vec![1, h]);
    let emb = b.reshape(&emb_row, vec![h]);
    let mut x = scale_embedding(&mut b, c, emb, vec![h]);
    // The per-layer input embeddings of this token (#4234), `[1, layers, width]`.
    let ple = a
        .ple
        .as_ref()
        .map(|w| ple_core::emit_input_head(&mut b, c, &k, w, &a.token, &x, 1));

    // An attention-free config reads no RoPE vector and no key mask; its
    // `Single` layout carries unread scalar placeholders instead.
    let (cos_vec, sin_vec, cos_local, sin_local) = if !has_kv {
        (k.zero.clone(), k.zero.clone(), None, None)
    } else if c.uses_mrope() {
        let positions = b.reshape(&a.pos, vec![3, 1]);
        let (cos, sin) = mrope_cos_sin(&mut b, c, &positions, 1);
        (
            b.reshape(&cos, vec![rot]),
            b.reshape(&sin, vec![rot]),
            None,
            None,
        )
    } else {
        let cos_row = b.dynamic_slice(k.cos_table(), &[&a.pos, &k.c0], vec![1, rot]);
        let cos_vec = b.reshape(&cos_row, vec![rot]);
        let sin_row = b.dynamic_slice(k.sin_table(), &[&a.pos, &k.c0], vec![1, rot]);
        let sin_vec = b.reshape(&sin_row, vec![rot]);
        // Dual-RoPE (Gemma3 / OLMo3): the local-base [rot] vectors for the sliding layers.
        let (cos_local, sin_local) = match (&k.cos_local, &k.sin_local) {
            (Some(ct), Some(st)) => {
                let cr = b.dynamic_slice(ct, &[&a.pos, &k.c0], vec![1, rot_local]);
                let cl = b.reshape(&cr, vec![rot_local]);
                let sr = b.dynamic_slice(st, &[&a.pos, &k.c0], vec![1, rot_local]);
                let sl = b.reshape(&sr, vec![rot_local]);
                (Some(cl), Some(sl))
            }
            _ => (None, None),
        };
        (cos_vec, sin_vec, cos_local, sin_local)
    };

    // mask: keys s valid iff s <= cache_len -> additive 0 / -1e30, shape [S]
    let (kmask, kmask_local) = if has_kv {
        decode_key_masks(&mut b, c, &k, &a.cache_len, seq)
    } else {
        (k.zero.clone(), None)
    };

    let layout = AttnLayout::Single {
        adapter_mode: a.adapter_mode.clone(),
        cos: cos_vec,
        sin: sin_vec,
        cos_local,
        sin_local,
        mask: kmask,
        mask_local: kmask_local,
        cache_len: a.cache_len.clone(),
        qscale: temperature_qscale(&mut b, c, &a.pos, has_kv),
    };

    let mut kcache = a.kcache.clone();
    let mut vcache = a.vcache.clone();

    for visit in c.layer_visits() {
        let lw = &a.layers[visit.layer];
        // Full transformer layer (attention + MLP, sequential or parallel), shared
        // with the ragged / prefill graphs (issues #494 / #498).
        x = emit_transformer_layer(
            &mut b,
            c,
            &k,
            lw,
            &visit,
            &x,
            &layout,
            &mut kcache,
            &mut vcache,
            &mut state,
            ple.as_ref(),
        );
        if visit.norm_after {
            x = emit_final_norm(
                &mut b,
                c,
                &k,
                &layout,
                &x,
                &a.final_norm,
                &a.final_norm_bias,
            );
        }
    }

    // --- tail: final norm (+ LayerNorm bias) + LM head (tied embed or untied
    // lm_head), the arch's final logit scaling (Gemma soft-cap / Cohere multiply /
    // Granite / MiniCPM divide), then optional on-device argmax ---
    let xf = emit_final_norm(
        &mut b,
        c,
        &k,
        &layout,
        &x,
        &a.final_norm,
        &a.final_norm_bias,
    );
    let logits = b.linear_proj(&xf, head_weight(&a.embed, &a.lm_head)); // [V]
    let logits = apply_logit_scale(&mut b, c, logits);
    let (out_val, out_ty) = if sample {
        let tok = b.argmax(&logits);
        (tok.name, Ty::scalar("i32").render())
    } else {
        (logits.name, Ty::f32(vec![c.vocab]).render())
    };

    let sig = render_signature(&decls);
    let cache_ty_s = cache_ty.render();
    // The prefill graph returns f32 caches, so the import signature stays f32
    // even when the decode global is narrowed; the conversion happens once here.
    let import_ty_s = Ty::f32(cache_ty.shape.clone()).render();
    let kv_import_body = if cache_elt == "f32" {
        format!(
            "    util.global.store %k, @kcache : {cache_ty_s}\n    util.global.store %v, @vcache : {cache_ty_s}\n"
        )
    } else {
        format!(
            "    %k_narrow = stablehlo.convert %k : ({import_ty_s}) -> {cache_ty_s}\n    %v_narrow = stablehlo.convert %v : ({import_ty_s}) -> {cache_ty_s}\n    util.global.store %k_narrow, @kcache : {cache_ty_s}\n    util.global.store %v_narrow, @vcache : {cache_ty_s}\n"
        )
    };
    // Issue #3060: the capability marker the shim probes. Its presence says the
    // decode entry takes token/pos/cache_len as ABI-level `i32` values, so the
    // shim pushes VM values instead of buffer views. An artifact without it keeps
    // the buffer-view path, which is why the bundle is not versioned.
    let scalar_inputs_entry = if scalar_abi {
        "  func.func public @scalar_inputs() {\n    return\n  }\n"
    } else {
        ""
    };
    let (kv_globals, kv_import_entry) = if has_kv {
        b.global_store("kcache", &kcache);
        b.global_store("vcache", &vcache);
        (
            format!(
                "  util.global private mutable @kcache : {cache_ty_s}\n  util.global private mutable @vcache : {cache_ty_s}\n"
            ),
            format!(
                "  func.func public @kv_import(%k: {import_ty_s}, %v: {import_ty_s}) {{\n{kv_import_body}    return\n  }}\n"
            ),
        )
    } else {
        (String::new(), String::new())
    };
    for (spec, value) in c.state_tensors().iter().zip(state.join(&mut b, &state_in)) {
        b.global_store(spec.name, &value);
    }
    let (state_globals, state_import_entry) = recurrent::decode_state_entries(c);
    format!(
        "{alias}module @decode_step {{\n{kv_globals}{state_globals}{native}  func.func public @main({sig}) -> {out_ty} {{\n{body}    return {l} : {out_ty}\n  }}\n{kv_import_entry}{state_import_entry}{scalar_inputs_entry}}}\n",
        alias = native.map(|(alias, _)| alias).unwrap_or(""),
        native = native.map(|(_, source)| source).unwrap_or(""),
        sig = sig,
        out_ty = out_ty,
        body = b.body(),
        l = out_val,
        scalar_inputs_entry = scalar_inputs_entry,
    )
}

// ===========================================================================
// batched decode: uniform-B (lockstep) static batched decode_step (#449 M3)
// ===========================================================================
//
// Stage 1 of the throughput milestone. All B sequences advance in lockstep at
// the SAME position, so `pos`, `cache_len`, and the key mask are shared scalars/
// vectors broadcast over the batch; only the token, the activations, and the KV
// cache carry a leading batch dim B. This turns each decode matmul from a
// batch-1 GEMV (bandwidth/launch-bound on the GPU) into a GEMM that reuses each
// weight across B rows. Signature mirrors `decode_step` with B prepended:
//   main(params..., token[B], pos, cache_len, kcache[B,L,S,nkv,d], vcache[...])
//       -> (token[B] | logits[B,V], kcache, vcache)
// Weights and their pytree-path locs are identical to the single-seq decode.

struct BatchedArgs {
    embed: Val,
    /// `None` for a norm without a weight (`Config::norm_weightless`).
    final_norm: Option<Val>,
    final_norm_bias: Option<Val>,
    lm_head: Option<Val>,
    layers: Vec<LayerW>,
    adapter_mode: Option<Val>,
    token: Val,     // [B] i32
    pos: Val,       // scalar i32 (shared across the batch)
    cache_len: Val, // scalar i32 (shared across the batch)
    kcache: Val,    // [B, L, context_capacity, nkv, d]
    vcache: Val,
}

fn build_batched_arg_schema(
    b: &mut Builder,
    c: &Config,
    bsz: usize,
) -> (Vec<ArgDecl>, BatchedArgs) {
    let h = c.hidden;
    let v = c.vocab;

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;

    let embed = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![v, h]),
        "params['embed']".into(),
    );
    let final_norm = take_norm_weight(&mut decls, &mut idx, c, "params['final_norm']".into());
    let final_norm = final_norm.map(|w| plamo2::offset_final_norm(b, c, w));
    let final_norm_bias = take_final_norm_bias(&mut decls, &mut idx, c);
    let lm_head = take_lm_head(&mut decls, &mut idx, c, b);

    let mut layers = Vec::with_capacity(c.n_layers);
    for li in 0..c.n_layers {
        layers.push(take_layer_weights(b, &mut decls, &mut idx, c, li));
    }

    let adapter_mode = c.phi4_lora.map(|_| {
        take_arg(
            &mut decls,
            &mut idx,
            Ty::new(vec![bsz], "i32"),
            "adapter_mode".into(),
        )
    });
    let token = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(vec![bsz], "i32"),
        "token".into(),
    );
    let pos = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(if c.uses_mrope() { vec![3] } else { vec![] }, "i32"),
        "pos".into(),
    );
    let cache_len = take_arg(&mut decls, &mut idx, Ty::scalar("i32"), "cache_len".into());
    let kcache = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![
            bsz,
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ]),
        "kcache".into(),
    );
    let vcache = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![
            bsz,
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ]),
        "vcache".into(),
    );

    (
        decls,
        BatchedArgs {
            embed,
            final_norm,
            final_norm_bias,
            lm_head,
            layers,
            adapter_mode,
            token,
            pos,
            cache_len,
            kcache,
            vcache,
        },
    )
}

/// HF half-split RoPE on x:[B, heads, d]; cos/sin are a single [d] vector for
/// the shared (lockstep) position, broadcast across the batch.
fn apply_rope_batched(
    b: &mut Builder,
    x: &Val,
    cos: &Val,
    sin: &Val,
    bsz: usize,
    heads: usize,
    d: usize,
) -> Val {
    let half = d / 2;
    let cos_b = b.broadcast(cos, &[2], vec![bsz, heads, d]); // [d] -> [B,heads,d]
    let sin_b = b.broadcast(sin, &[2], vec![bsz, heads, d]);
    let xc = b.multiply(x, &cos_b);
    let x1 = b.slice(x, &[(0, bsz), (0, heads), (0, half)]);
    let x2 = b.slice(x, &[(0, bsz), (0, heads), (half, d)]);
    let nx2 = b.negate(&x2);
    let rh = b.concatenate(&nx2, &x1, 2);
    let rs = b.multiply(&rh, &sin_b);
    b.add(&xc, &rs)
}

/// Emit the uniform-B batched `decode_step` module text for a static batch size
/// `bsz`. With `sample`, the graph ends in a per-row on-device argmax and
/// returns `[B]` token ids; otherwise it returns `[B, V]` logits.
pub fn emit_decode_batched(c: &Config, bsz: usize, sample: bool) -> Result<String, String> {
    emit_decode_batched_with(c, bsz, sample, precision_from_env())
}

/// The uniform-`B` batched decode. A recurrent-state config is an `Err`
/// (issue #3338): this validation-only graph has no state contract.
pub fn emit_decode_batched_with(
    c: &Config,
    bsz: usize,
    sample: bool,
    precision: Precision,
) -> Result<String, String> {
    c.validate_layer_loop()?;
    c.check_loop_buffers(bsz)?;
    c.reject_recurrent("uniform batched decode")?;
    // This superseded graph inlines its own attention with one head shape
    // for every layer; the serve path decodes through the ragged graph. A
    // lockstep prototype on the shared `layer_attn` accessors decoded Gemma 4
    // and Llama 4 no faster than the ragged graph (issue #4255, README).
    if c.layer_attn_table.is_some() {
        return Err(
            "the OpenXLA uniform batched decode graph does not support per-layer \
             attention shapes (Gemma 4) or schedules (Llama 4, gpt-oss); use the ragged decode graph"
                .to_string(),
        );
    }
    if c.attn_sinks {
        return Err(
            "uniform batched decode keeps its own attention, which has no \
                    attention sinks; use the ragged decode for this model"
                .to_string(),
        );
    }
    if c.attn_temperature.is_some() {
        return Err(
            "the OpenXLA uniform batched decode graph has no position-dependent query \
             scale (Ministral 3 `llama_4_scaling_beta`); use the ragged decode graph"
                .to_string(),
        );
    }
    if c.layernorm {
        return Err(
            "the OpenXLA uniform batched decode graph normalizes with RMSNorm only and has \
             no LayerNorm (OLMo, StarCoder2, StableLM, Cohere); use the ragged decode graph"
                .to_string(),
        );
    }
    if c.per_layer_input.is_some() {
        return Err(
            "the OpenXLA uniform batched decode graph has no per-layer input \
             embeddings; use the ragged decode graph"
                .to_string(),
        );
    }
    // This graph hardcodes full attention, ordinary RoPE, pre-norm and
    // SwiGLU. Do not silently discard a looped layer's mask or weights.
    if c.layer_loop.is_some_and(|l| l.passes > 1) {
        let unsupported = [
            (c.attn_window().is_some(), "windowed attention"),
            (c.mla.is_some(), "MLA"),
            (c.phi4_lora.is_some(), "Phi4MM adapters"),
            (c.layer_mlp_widths.is_some(), "per-layer MLP widths"),
            (c.q_gate || c.qk_norm.is_some(), "query gates or q/k norms"),
            (
                c.rope_interleaved
                    || c.rotary_width() != c.head_dim
                    || (0..c.n_layers).any(|li| !c.layer_uses_rope(li)),
                "interleaved, partial or disabled RoPE",
            ),
            (
                c.norm_style != NormStyle::Plain
                    || c.norm_one_plus
                    || c.norm_weightless
                    || c.parallel_block
                    || c.dense_mlp
                    || c.mlp_geglu
                    || c.mlp_bias
                    || c.attn_o_bias
                    || (0..c.n_layers).any(|li| !c.layer_has_post_mixer_norm(li)),
                "a nonstandard pre-norm or FFN block",
            ),
            (
                c.embed_scale
                    || c.embedding_multiplier.is_some()
                    || c.residual_multiplier.is_some()
                    || c.attn_logit_softcap.is_some()
                    || c.final_logit_softcap.is_some()
                    || c.logit_mul.is_some()
                    || c.logit_div.is_some(),
                "embedding, residual or logit scaling",
            ),
        ];
        if let Some((_, reason)) = unsupported.into_iter().find(|&(present, _)| present) {
            return Err(format!(
                "uniform batched decode cannot combine a layer loop with {reason}; use ragged decode"
            ));
        }
    }
    Ok(emit_decode_batched_impl(c, bsz, sample, precision))
}

fn emit_decode_batched_impl(c: &Config, bsz: usize, sample: bool, precision: Precision) -> String {
    assert!(
        c.mla.is_none(),
        "uniform lockstep decode does not support MLA; use ragged decode"
    );
    assert!(
        c.phi4_lora.is_none(),
        "Phi4MM requires per-row ragged decode; uniform batched decode cannot carry request-scoped adapter modes"
    );
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout);
    let (decls, a) = build_batched_arg_schema(&mut b, c, bsz);
    let k = emit_consts(&mut b, c);

    let h = c.hidden;
    let d = c.head_dim;
    let nq = c.n_q;
    let nkv = c.n_kv;
    let g = c.group();
    let seq = c.context_capacity;

    // --- head: per-row embed gather, shared rope vectors, shared key mask ---
    let tok_idx = b.reshape(&a.token, vec![bsz, 1]);
    let mut x = b.gather(&a.embed, &tok_idx); // [B, H]

    // pos is shared (lockstep), so cos/sin are one [d] vector for every row.
    let (cos_vec, sin_vec) = if c.uses_mrope() {
        let positions = b.reshape(&a.pos, vec![3, 1]);
        let (cos, sin) = mrope_cos_sin(&mut b, c, &positions, 1);
        (b.reshape(&cos, vec![d]), b.reshape(&sin, vec![d]))
    } else {
        let cos_row = b.dynamic_slice(k.cos_table(), &[&a.pos, &k.c0], vec![1, d]);
        let cos_vec = b.reshape(&cos_row, vec![d]);
        let sin_row = b.dynamic_slice(k.sin_table(), &[&a.pos, &k.c0], vec![1, d]);
        let sin_vec = b.reshape(&sin_row, vec![d]);
        (cos_vec, sin_vec)
    };

    // shared key mask [S]: key s valid iff s <= cache_len -> additive 0 / -1e30
    let ii = b.iota(seq);
    let clen_b = b.broadcast(&a.cache_len, &[], vec![seq]);
    let valid = b.compare("LE", &ii, &clen_b, "SIGNED");
    let zeros_s = b.broadcast(&k.zero, &[], vec![seq]);
    let negs_s = b.broadcast(&k.neg_big, &[], vec![seq]);
    let kmask = b.select(&valid, &zeros_s, &negs_s);

    let mut kcache = a.kcache.clone();
    let mut vcache = a.vcache.clone();

    for visit in c.layer_visits() {
        let li = visit.layer;
        let lw = &a.layers[li];
        let slab = visit
            .kv_slab
            .expect("uniform-B batched decode is emitted only for attention layers");

        // attention block (RMSNorm over H reuses the [N,H] seq variant, N=B). The
        // superseded uniform-B batched graph serves only the pre-norm families
        // (Llama / Qwen2), which always carry `input_layernorm`.
        let in_ln = lw
            .in_ln
            .as_ref()
            .expect("uniform-B batched decode is emitted only for pre-norm archs");
        let hn = rms_norm_seq(&mut b, &x, Some(in_ln), &k, bsz, h); // [B, H]
        let q = b.linear_seq_proj(&hn, lw.wq.as_ref().expect("ordinary q projection")); // [B, qd]
        let q = add_proj_bias_seq(&mut b, q, &lw.bq, bsz, nq * d);
        let q = b.reshape(&q, vec![bsz, nq, d]);
        let kk = b.linear_seq_proj(&hn, lw.wk.as_ref().expect("ordinary k projection")); // [B, kv]
        let kk = add_proj_bias_seq(&mut b, kk, &lw.bk, bsz, nkv * d);
        let kk = b.reshape(&kk, vec![bsz, nkv, d]);
        let vv = b.linear_seq_proj(&hn, lw.wv.as_ref().expect("ordinary v projection")); // [B, kv]
        let vv = add_proj_bias_seq(&mut b, vv, &lw.bv, bsz, nkv * d);
        let vv = b.reshape(&vv, vec![bsz, nkv, d]);

        let q = apply_rope_batched(&mut b, &q, &cos_vec, &sin_vec, bsz, nq, d);
        let kk = apply_rope_batched(&mut b, &kk, &cos_vec, &sin_vec, bsz, nkv, d);

        // write new K/V at [:, slab, cache_len] across all B rows
        let k_upd = b.reshape(&kk, vec![bsz, 1, 1, nkv, d]);
        kcache = b.dynamic_update_slice(
            &kcache,
            &k_upd,
            &[&k.c0, &k.layer_idx[slab], &a.cache_len, &k.c0, &k.c0],
        );
        let v_upd = b.reshape(&vv, vec![bsz, 1, 1, nkv, d]);
        vcache = b.dynamic_update_slice(
            &vcache,
            &v_upd,
            &[&k.c0, &k.layer_idx[slab], &a.cache_len, &k.c0, &k.c0],
        );

        // read this visit's cache slabs [B, S, nkv, d]
        let kl = b.slice(
            &kcache,
            &[(0, bsz), (slab, slab + 1), (0, seq), (0, nkv), (0, d)],
        );
        let kl = b.reshape(&kl, vec![bsz, seq, nkv, d]);
        let vl = b.slice(
            &vcache,
            &[(0, bsz), (slab, slab + 1), (0, seq), (0, nkv), (0, d)],
        );
        let vl = b.reshape(&vl, vec![bsz, seq, nkv, d]);

        // GQA scores: batch over (B, kv head). q head kv*g+grp attends kv head
        // kv. Output [B, nkv, g, S] reshapes to [B, nq, S] (head = kv*g+grp).
        let q_r = b.reshape(&q, vec![bsz, nkv, g, d]);
        let scores = b.dot_general(
            &q_r,
            &kl,
            &[0, 1],
            &[0, 2],
            &[3],
            &[3],
            vec![bsz, nkv, g, seq],
        );
        let scores = b.reshape(&scores, vec![bsz, nq, seq]);
        let scale_b = b.broadcast(&k.scale, &[], vec![bsz, nq, seq]);
        let scores = b.multiply(&scores, &scale_b);
        let kmask_b = b.broadcast(&kmask, &[2], vec![bsz, nq, seq]);
        let scores = b.add(&scores, &kmask_b);

        // softmax over the key axis (dim 2)
        let m = b.reduce_max(&scores, 2, &k.neg_inf); // [B, nq]
        let m_b = b.broadcast(&m, &[0, 1], vec![bsz, nq, seq]);
        let sh = b.subtract(&scores, &m_b);
        let e = b.exponential(&sh);
        let s = b.reduce_add(&e, 2, &k.zero); // [B, nq]
        let s_b = b.broadcast(&s, &[0, 1], vec![bsz, nq, seq]);
        let attn = b.divide(&e, &s_b); // [B, nq, S]

        // context: o[b,h,d] = sum_s attn[b,h,s] * vl[b,s,h/g,d]
        let attn_r = b.reshape(&attn, vec![bsz, nkv, g, seq]);
        let o = b.dot_general(
            &attn_r,
            &vl,
            &[0, 1],
            &[0, 2],
            &[3],
            &[1],
            vec![bsz, nkv, g, d],
        );
        let o = b.reshape(&o, vec![bsz, nq, d]);
        let o = b.reshape(&o, vec![bsz, nq * d]);
        let attn_out = b.linear_seq_proj(&o, lw.wo.as_ref().expect("ordinary output projection")); // [B, H]
        x = b.add(&x, &attn_out);

        // FFN: the MoE block (issue #500) on a MoE layer, else the dense SwiGLU MLP
        // `down( silu(x@gate^T) * (x@up^T) )`. The superseded uniform-B graph serves
        // only the gated, sequential families, so `post_ln` / `gate` are always
        // present (the dense-arch-pack graphs use the ragged serve path); the dense
        // branch emits the exact op sequence it did before, so it stays byte-for-byte
        // identical.
        if c.is_moe_layer(li) {
            let m = c.moe.as_ref().expect("a MoE layer has a MoeConfig");
            let mw = lw.moe.as_ref().expect("a MoE layer has expert weights");
            let hn2 = rms_norm_seq(
                &mut b,
                &x,
                Some(lw.post_ln.as_ref().expect("batched decode: post_ln")),
                &k,
                bsz,
                h,
            );
            let moe_out =
                moe::moe_block(&mut b, c, m, mw, &k, &hn2, None, bsz, MoeDispatch::Decode);
            x = b.add(&x, &moe_out);
        } else {
            let hn2 = rms_norm_seq(
                &mut b,
                &x,
                Some(lw.post_ln.as_ref().expect("batched decode: post_ln")),
                &k,
                bsz,
                h,
            );
            let gate = b.linear_seq_proj(&hn2, lw.gate.as_ref().expect("batched decode: gate")); // [B, inter]
            let up = b.linear_seq_proj(&hn2, LayerW::dense(&lw.up)); // [B, inter]
            let neg = b.negate(&gate);
            let ex = b.exponential(&neg);
            let one_b = b.broadcast(&k.one, &[], vec![bsz, c.inter]);
            let denom = b.add(&one_b, &ex);
            let sig = b.divide(&one_b, &denom);
            let silu = b.multiply(&gate, &sig);
            let act = b.multiply(&silu, &up);
            let down = b.linear_seq_proj(&act, LayerW::dense(&lw.down)); // [B, H]
            x = b.add(&x, &down);
        }
        if visit.norm_after {
            x = rms_norm_seq(&mut b, &x, a.final_norm.as_ref(), &k, bsz, h);
        }
    }

    // --- tail: final norm + LM head (tied embed or untied lm_head) -> [B, V],
    // optional per-row argmax ---
    let xf = rms_norm_seq(&mut b, &x, a.final_norm.as_ref(), &k, bsz, h); // [B, H]
    let logits = b.linear_seq_proj(&xf, head_weight(&a.embed, &a.lm_head)); // [B, V]
    let (out_val, out_ty) = if sample {
        let tok = b.argmax_batched(&logits);
        (tok.name, Ty::new(vec![bsz], "i32").render())
    } else {
        (logits.name, Ty::f32(vec![bsz, c.vocab]).render())
    };

    let sig = render_signature(&decls);
    let cache_ty = Ty::f32(vec![
        bsz,
        c.attn_layer_count(),
        seq,
        c.cache_heads(),
        c.cache_dim(),
    ])
    .render();
    format!(
        "module @decode_step {{\n  func.func public @main({sig}) -> ({out_ty}, {cache_ty}, {cache_ty}) {{\n{body}    return {l}, {kc}, {vc} : {out_ty}, {cache_ty}, {cache_ty}\n  }}\n}}\n",
        sig = sig,
        out_ty = out_ty,
        cache_ty = cache_ty,
        body = b.body(),
        l = out_val,
        kc = kcache.name,
        vc = vcache.name,
    )
}

// ===========================================================================
// ragged decode: continuous-batching decode_step (#449 M3 Stage 2a)
// ===========================================================================
//
// Like the uniform-B graph, but each row carries its OWN position and length, so
// sequences of different lengths can share the batch (the continuous-batching
// requirement). Versus uniform-B: `pos` and `cache_len` are `[B]` (per row);
// RoPE cos/sin are a per-row gather `[B, d]` from the table by `pos[B]`; the key
// mask is per-row `[B, S]` (valid iff `s <= cache_len[b]`); and the KV write is
// unrolled per row, each row writing its new K/V at its own `pos[b]` (the shared-
// offset `dynamic_update_slice` no longer applies). The attention contractions
// and the LM head are identical to uniform-B; the per-row mask carries the
// raggedness.

struct RaggedArgs {
    embed: Val,
    /// `None` for a norm without a weight (`Config::norm_weightless`).
    final_norm: Option<Val>,
    final_norm_bias: Option<Val>,
    lm_head: Option<Val>,
    /// The model-level per-layer input embedding weights (#4234).
    ple: Option<ple_core::PleModelW>,
    layers: Vec<LayerW>,
    adapter_mode: Option<Val>,
    token: Val,     // [B] i32
    pos: Val,       // [B] i32 (per row)
    cache_len: Val, // [B] i32 (per row)
    /// `[B, L, context_capacity, nkv, d]` K and V; `None` for an
    /// attention-free model, whose ragged graph has no KV at all (#3340).
    kv: Option<(Val, Val)>,
    /// One `[B, ...dims]` tensor per [`Config::state_tensors`] entry, after the
    /// KV inputs; empty for an attention-only model.
    state: Vec<Val>,
}

fn build_ragged_arg_schema(b: &mut Builder, c: &Config, bsz: usize) -> (Vec<ArgDecl>, RaggedArgs) {
    let h = c.hidden;
    let v = c.vocab;

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;

    let embed = take_arg(
        &mut decls,
        &mut idx,
        Ty::f32(vec![v, h]),
        "params['embed']".into(),
    );
    let final_norm = take_norm_weight(&mut decls, &mut idx, c, "params['final_norm']".into());
    let final_norm = final_norm.map(|w| plamo2::offset_final_norm(b, c, w));
    let final_norm_bias = take_final_norm_bias(&mut decls, &mut idx, c);
    let lm_head = take_lm_head(&mut decls, &mut idx, c, b);
    // Model-level per-layer input embedding weights (#4234), after the head
    // and before the layers, where `weight_specs` lists them.
    let ple = ple_core::take_model_weights(b, &mut decls, &mut idx, c);

    let mut layers = Vec::with_capacity(c.n_layers);
    for li in 0..c.n_layers {
        layers.push(take_layer_weights(b, &mut decls, &mut idx, c, li));
    }

    let adapter_mode = c.phi4_lora.map(|_| {
        take_arg(
            &mut decls,
            &mut idx,
            Ty::new(vec![bsz], "i32"),
            "adapter_mode".into(),
        )
    });
    let token = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(vec![bsz], "i32"),
        "token".into(),
    );
    let pos = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(
            if c.uses_mrope() {
                vec![bsz, 3]
            } else {
                vec![bsz]
            },
            "i32",
        ),
        "pos".into(),
    );
    let cache_len = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(vec![bsz], "i32"),
        "cache_len".into(),
    );
    let kv = c.has_kv_cache().then(|| {
        let cache_ty = Ty::f32(vec![
            bsz,
            c.attn_layer_count(),
            c.context_capacity,
            c.cache_heads(),
            c.cache_dim(),
        ]);
        let kcache = take_arg(&mut decls, &mut idx, cache_ty.clone(), "kcache".into());
        let vcache = take_arg(&mut decls, &mut idx, cache_ty, "vcache".into());
        (kcache, vcache)
    });
    let state = recurrent::take_batched_state_args(&mut decls, &mut idx, c, bsz);

    (
        decls,
        RaggedArgs {
            embed,
            final_norm,
            final_norm_bias,
            lm_head,
            ple,
            layers,
            adapter_mode,
            token,
            pos,
            cache_len,
            kv,
            state,
        },
    )
}

/// Emit the ragged (continuous-batching) `decode_step` module for a static batch
/// size `bsz`. With `sample`, ends in a per-row on-device argmax returning `[B]`
/// token ids; otherwise returns `[B, V]` logits.
pub fn emit_decode_ragged(c: &Config, bsz: usize, sample: bool) -> Result<String, String> {
    emit_decode_ragged_with(c, bsz, sample, precision_from_env())
}

pub fn emit_decode_ragged_with(
    c: &Config,
    bsz: usize,
    sample: bool,
    precision: Precision,
) -> Result<String, String> {
    emit_decode_ragged_with_native(c, bsz, sample, precision, None)
}

/// Emit the ragged `decode_step` module, optionally with the native packed
/// multi-row GEMV (issue #2922).
///
/// `native` carries the target alias and the `hal.executable.source` block that
/// embeds the compiled HIP kernel. When it is present the projections stay
/// packed and the rank-2 calls go through the multi-row exports, which reduce
/// every activation row against one weight read; when it is absent the graph is
/// the same f16 one emitted before this issue.
///
/// An attention-free recurrent config (Mamba2) threads its per-slot state
/// through the graph (issue #3340). Hybrids append state after their compact
/// attention-only KV region (issue #3344).
pub fn emit_decode_ragged_with_native(
    c: &Config,
    bsz: usize,
    sample: bool,
    precision: Precision,
    native: Option<(&str, &str)>,
) -> Result<String, String> {
    c.validate_layer_loop()?;
    c.check_loop_buffers(bsz)?;
    Ok(emit_decode_ragged_impl(c, bsz, sample, precision, native))
}

fn emit_decode_ragged_impl(
    c: &Config,
    bsz: usize,
    sample: bool,
    precision: Precision,
    native: Option<(&str, &str)>,
) -> String {
    assert!(
        native.is_none() || bsz <= crate::native_qmv::MAX_BATCH,
        "the multi-row native GEMV supports B <= MAX_BATCH"
    );
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout)
        .with_detached_shared_projections(c.detach_shared_projections)
        .with_native_proj(native.is_some());
    let (decls, a) = build_ragged_arg_schema(&mut b, c, bsz);
    let k = emit_consts(&mut b, c);
    // Constant row indices 0..bsz for the per-row KV-write dim-0 offsets.
    let row_idx: Vec<Val> = (0..bsz).map(|i| b.const_i32(i as i32)).collect();

    let h = c.hidden;
    let seq = c.context_capacity;
    let has_kv = a.kv.is_some();

    // --- head: per-row embed gather, per-row rope gather, per-row key mask ---
    let tok_idx = b.reshape(&a.token, vec![bsz, 1]);
    let emb = b.gather(&a.embed, &tok_idx); // [B, H]
    let mut x = scale_embedding(&mut b, c, emb, vec![bsz, h]);
    // Each row's per-layer input embeddings (#4234), `[B, layers, width]`.
    let ple = a
        .ple
        .as_ref()
        .map(|w| ple_core::emit_input_head(&mut b, c, &k, w, &a.token, &x, bsz));

    // each row's rope vectors come from its own position: gather [B,d] by pos[B]
    // An attention-free config reads no RoPE vector and no key mask; its
    // `Ragged` layout carries unread scalar placeholders instead (#3340).
    let (cos, sin, cos_local, sin_local) = if !has_kv {
        (k.zero.clone(), k.zero.clone(), None, None)
    } else if c.uses_mrope() {
        let positions = b.transpose(&a.pos, &[1, 0]);
        let (cos, sin) = mrope_cos_sin(&mut b, c, &positions, bsz);
        (cos, sin, None, None)
    } else {
        let pos_idx = b.reshape(&a.pos, vec![bsz, 1]);
        let cos = b.gather(k.cos_table(), &pos_idx); // [B, d]
        let sin = b.gather(k.sin_table(), &pos_idx); // [B, d]
        // Dual-RoPE (Gemma3 / OLMo3): per-row local-base gathers for the sliding layers.
        let (cos_local, sin_local) = match (&k.cos_local, &k.sin_local) {
            (Some(ct), Some(st)) => (Some(b.gather(ct, &pos_idx)), Some(b.gather(st, &pos_idx))),
            _ => (None, None),
        };
        (cos, sin, cos_local, sin_local)
    };

    // per-row key mask [B,S]: key s valid for row b iff s <= cache_len[b]
    let (kmask, kmask_local) = if has_kv {
        ragged_key_masks(&mut b, c, &k, &a.cache_len, bsz, seq)
    } else {
        (k.zero.clone(), None)
    };

    let layout = AttnLayout::Ragged {
        bsz,
        adapter_mode: a.adapter_mode.clone(),
        cos,
        sin,
        cos_local,
        sin_local,
        mask: kmask,
        mask_local: kmask_local,
        // M-RoPE KV writes are indexed by physical cache length while the
        // distinct position input may include a signed per-slot delta. Preserve
        // the byte-exact legacy 1D graph, whose ABI validates pos == cache_len.
        pos: if c.uses_mrope() {
            a.cache_len.clone()
        } else {
            a.pos.clone()
        },
        row_idx,
        qscale: temperature_qscale(&mut b, c, &a.pos, has_kv),
    };

    // An attention-free model never touches these placeholders.
    let (mut kcache, mut vcache) =
        a.kv.clone()
            .unwrap_or_else(|| (k.zero.clone(), k.zero.clone()));
    let mut state = RecurrentLayers::split_rows(&mut b, c, &a.state, bsz);

    for visit in c.layer_visits() {
        let lw = &a.layers[visit.layer];
        // Full transformer layer, shared with the single / prefill graphs.
        x = emit_transformer_layer(
            &mut b,
            c,
            &k,
            lw,
            &visit,
            &x,
            &layout,
            &mut kcache,
            &mut vcache,
            &mut state,
            ple.as_ref(),
        );
        if visit.norm_after {
            x = emit_final_norm(
                &mut b,
                c,
                &k,
                &layout,
                &x,
                &a.final_norm,
                &a.final_norm_bias,
            );
        }
    }

    let xf = emit_final_norm(
        &mut b,
        c,
        &k,
        &layout,
        &x,
        &a.final_norm,
        &a.final_norm_bias,
    );
    let logits = b.linear_seq_proj(&xf, head_weight(&a.embed, &a.lm_head)); // [B, V]
    // Final logit scaling (Gemma soft-cap / Cohere multiply / Granite / MiniCPM
    // divide), per row; argmax-invariant but kept for exactness.
    let logits = apply_logit_scale(&mut b, c, logits);
    let (out_val, out_ty) = if sample {
        let tok = b.argmax_batched(&logits);
        (tok.name, Ty::new(vec![bsz], "i32").render())
    } else {
        (logits.name, Ty::f32(vec![bsz, c.vocab]).render())
    };

    // Results: the token or logits, then K and V when the model has attention,
    // then one `[B, ...dims]` result per state tensor in spec order.
    let mut results = vec![(out_val, out_ty)];
    if has_kv {
        let cache_ty = Ty::f32(vec![
            bsz,
            c.attn_layer_count(),
            seq,
            c.cache_heads(),
            c.cache_dim(),
        ])
        .render();
        results.push((kcache.name.clone(), cache_ty.clone()));
        results.push((vcache.name.clone(), cache_ty));
    }
    for value in state.join_rows(&mut b, &a.state) {
        let ty = value.ty.render();
        results.push((value.name, ty));
    }
    let names: Vec<&str> = results.iter().map(|(name, _)| name.as_str()).collect();
    let types: Vec<&str> = results.iter().map(|(_, ty)| ty.as_str()).collect();
    let sig = render_signature(&decls);
    format!(
        "{alias}module @decode_step {{\n{native}  func.func public @main({sig}) -> ({tys}) {{\n{body}    return {vals} : {tys}\n  }}\n}}\n",
        alias = native.map(|(alias, _)| alias).unwrap_or(""),
        native = native.map(|(_, source)| source).unwrap_or(""),
        sig = sig,
        tys = types.join(", "),
        body = b.body(),
        vals = names.join(", "),
    )
}

// ===========================================================================
// prefill: bucketed multi-token prompt processing
// ===========================================================================
//
// Signature mirrors spike/openxla/model_jax.py `prefill`:
//   main(params..., tokens[Lp], positions[Lp], real_len)
//       -> (last_logits[V], kcache, vcache)
// Unlike decode, prefill takes NO input caches: it zero-initializes them and
// returns the prompt's K/V written into the [0:Lp] block. The whole prompt is
// processed at once over an [Lp] sequence axis with an [Lp,Lp] causal mask, and
// the returned logit is the row at real_len-1 (the last real prompt token).

/// Which stable prefill entry schema to build. The token entry remains unchanged;
/// the embeddings entry replaces `tokens` with post-scale hidden states and adds
/// an explicit additive attention bias.
#[derive(Clone, Copy)]
enum PrefillInputKind {
    Tokens,
    Embeddings,
    DeepStack,
}

enum PrefillInput {
    Tokens(Val),
    Embeddings { hidden: Val, attention_bias: Val },
    DeepStack(Box<DeepStackPrefillInput>),
}

struct DeepStackPrefillInput {
    hidden: Val,
    attention_bias: Val,
    visual_positions: Val,
    layer_features: Val,
    layer_indices: Val,
    actual_layer_count: Val,
    actual_visual_count: Val,
}

/// Prefill arg handles. Weights are identical to decode (same order/locs), which
/// intentionally retains `params['embed']`: token prefill gathers from it and a
/// tied embeddings prefill reuses it as the LM head. The trailing schema is:
///
/// - token: `tokens`, `positions`, `real_len`;
/// - embeddings: `embeddings`, `positions`, `real_len`, `attention_bias`.
struct PrefillArgs {
    weights: PrefillWeights,
    adapter_mode: Option<Val>,
    input: PrefillInput,
    positions: Val,
    real_len: Val,
}

/// The weight arguments every prefill function declares first.
struct PrefillWeights {
    embed: Val,
    /// `None` for a norm without a weight (`Config::norm_weightless`).
    final_norm: Option<Val>,
    final_norm_bias: Option<Val>,
    lm_head: Option<Val>,
    /// The model-level per-layer input embedding weights (#4234).
    ple: Option<ple_core::PleModelW>,
    layers: Vec<LayerW>,
}

fn build_prefill_arg_schema(
    b: &mut Builder,
    c: &Config,
    lp: usize,
    input_kind: PrefillInputKind,
) -> (Vec<ArgDecl>, PrefillArgs) {
    let h = c.hidden;

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;

    let weights = take_prefill_weights(b, &mut decls, &mut idx, c);

    let adapter_mode = c.phi4_lora.map(|_| {
        take_arg(
            &mut decls,
            &mut idx,
            Ty::scalar("i32"),
            "adapter_mode".into(),
        )
    });
    let (tokens, embeddings) = match input_kind {
        PrefillInputKind::Tokens => (
            Some(take_arg(
                &mut decls,
                &mut idx,
                Ty::new(vec![lp], "i32"),
                "tokens".into(),
            )),
            None,
        ),
        PrefillInputKind::Embeddings | PrefillInputKind::DeepStack => (
            None,
            Some(take_arg(
                &mut decls,
                &mut idx,
                Ty::f32(vec![lp, h]),
                "embeddings".into(),
            )),
        ),
    };
    let positions = take_arg(
        &mut decls,
        &mut idx,
        Ty::new(
            if c.uses_mrope() {
                vec![3, lp]
            } else {
                vec![lp]
            },
            "i32",
        ),
        "positions".into(),
    );
    let real_len = take_arg(&mut decls, &mut idx, Ty::scalar("i32"), "real_len".into());
    let input = match (tokens, embeddings, input_kind) {
        (None, Some(hidden), PrefillInputKind::Embeddings) => PrefillInput::Embeddings {
            hidden,
            attention_bias: take_arg(
                &mut decls,
                &mut idx,
                Ty::f32(vec![lp, lp]),
                "attention_bias".into(),
            ),
        },
        (None, Some(hidden), PrefillInputKind::DeepStack) => {
            let schema = c
                .deepstack
                .as_ref()
                .expect("DeepStack prefill requires a declared schema");
            let layer_count = schema.target_layer_indices.len();
            let max_visual = schema.max_visual_positions;
            PrefillInput::DeepStack(Box::new(DeepStackPrefillInput {
                hidden,
                attention_bias: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::f32(vec![lp, lp]),
                    "attention_bias".into(),
                ),
                visual_positions: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::new(vec![max_visual], "i32"),
                    "deepstack.visual_positions".into(),
                ),
                layer_features: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::f32(vec![layer_count, max_visual, c.hidden]),
                    "deepstack.layer_features".into(),
                ),
                layer_indices: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::new(vec![layer_count], "i32"),
                    "deepstack.layer_indices".into(),
                ),
                actual_layer_count: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::scalar("i32"),
                    "deepstack.actual_layer_count".into(),
                ),
                actual_visual_count: take_arg(
                    &mut decls,
                    &mut idx,
                    Ty::scalar("i32"),
                    "deepstack.actual_visual_count".into(),
                ),
            }))
        }
        (Some(tokens), None, PrefillInputKind::Tokens) => PrefillInput::Tokens(tokens),
        _ => unreachable!("each prefill schema has exactly one input representation"),
    };

    (
        decls,
        PrefillArgs {
            weights,
            adapter_mode,
            input,
            positions,
            real_len,
        },
    )
}

/// Declare every weight argument of a prefill function, in `weight_specs`
/// order.
fn take_prefill_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
) -> PrefillWeights {
    let embed = take_arg(
        decls,
        idx,
        Ty::f32(vec![c.vocab, c.hidden]),
        "params['embed']".into(),
    );
    let final_norm = take_norm_weight(decls, idx, c, "params['final_norm']".into());
    let final_norm = final_norm.map(|w| plamo2::offset_final_norm(b, c, w));
    let final_norm_bias = take_final_norm_bias(decls, idx, c);
    let lm_head = take_lm_head(decls, idx, c, b);
    // Model-level per-layer input embedding weights (#4234), after the head
    // and before the layers, where `weight_specs` lists them.
    let ple = ple_core::take_model_weights(b, decls, idx, c);
    let layers = (0..c.n_layers)
        .map(|li| take_layer_weights(b, decls, idx, c, li))
        .collect();
    PrefillWeights {
        embed,
        final_norm,
        final_norm_bias,
        lm_head,
        ple,
        layers,
    }
}

/// RMSNorm over a sequence: x:[Lp, H] -> per-row x * rsqrt(mean(x*x)+eps) * w.
/// `w` is `None` for a norm without a weight.
fn rms_norm_seq(
    b: &mut Builder,
    x: &Val,
    w: Option<&Val>,
    k: &Consts,
    lp: usize,
    hidden: usize,
) -> Val {
    let sq = b.multiply(x, x);
    let ssum = b.reduce_add(&sq, 1, &k.zero); // [Lp]
    let hb = b.broadcast(&k.hidden_f, &[], vec![lp]);
    let mean = b.divide(&ssum, &hb); // [Lp]
    let epsb = b.broadcast(&k.eps, &[], vec![lp]);
    let meps = b.add(&mean, &epsb);
    let r = b.rsqrt(&meps); // [Lp]
    let rb = b.broadcast(&r, &[0], vec![lp, hidden]); // [Lp, H]
    let xr = b.multiply(x, &rb);
    let Some(w) = w else {
        return xr;
    };
    let wb = b.broadcast(w, &[1], vec![lp, hidden]); // [H] -> [Lp, H]
    b.multiply(&xr, &wb)
}

/// HF RoPE on the seq / ragged activations x:[N, heads, d] (N = Lp for prefill,
/// bsz for ragged decode); cos/sin are per-row `[N, rd]` (rotary width). Shared by
/// both graph kinds (they differ only in the row count). Full or partial RoPE,
/// half-split or interleaved, per `c`. Byte-identical to the inlined half-split for
/// the Llama family.
#[allow(clippy::too_many_arguments)]
fn apply_rope_seq(
    b: &mut Builder,
    c: &Config,
    la: &LayerAttn,
    x: &Val,
    cos: &Val,
    sin: &Val,
    n: usize,
    heads: usize,
) -> Val {
    let d = la.head_dim;
    let rd = la.rotary_width;
    if rd == d {
        return rotate_seq(b, c, x, cos, sin, n, heads, rd);
    }
    let x_rot = b.slice(x, &[(0, n), (0, heads), (0, rd)]);
    let x_pass = b.slice(x, &[(0, n), (0, heads), (rd, d)]);
    let rotated = rotate_seq(b, c, &x_rot, cos, sin, n, heads, rd);
    b.concatenate(&rotated, &x_pass, 2)
}

/// The MLX Qwen axis source for each half-rotary frequency column.
pub(crate) fn mrope_axis_selector(c: &Config) -> Result<Vec<usize>, String> {
    let mrope = c
        .mrope
        .as_ref()
        .ok_or_else(|| "M-RoPE axis selection requires an M-RoPE config".to_string())?;
    let half = c.rotary_width() / 2;
    let selector = match mrope.layout {
        MropeLayout::Chunked => {
            let mut selector = Vec::with_capacity(half);
            for (axis, &width) in mrope.sections.iter().enumerate() {
                selector.extend(std::iter::repeat_n(axis, width));
            }
            selector
        }
        MropeLayout::Interleaved => {
            // Match `InterleavedMRoPE::apply_interleaved_mrope` in the MLX Qwen3
            // implementation: temporal is the default, and H/W overwrite the
            // step-3 columns within their configured windows.
            let mut selector = vec![0usize; half];
            for (offset, &section_len) in mrope.sections[1..].iter().enumerate() {
                let axis = offset + 1;
                let mut index = axis;
                while index < section_len * 3 {
                    if index < selector.len() {
                        selector[index] = axis;
                    }
                    index += 3;
                }
            }
            selector
        }
    };
    if selector.len() != half {
        return Err(format!(
            "M-RoPE axis selector has {} columns, expected {half}",
            selector.len()
        ));
    }
    Ok(selector)
}

/// Build dynamic M-RoPE cos/sin values for explicit signed coordinates.
///
/// `positions` is `[3, N]` ordered temporal/height/width. Unlike the ordinary
/// one-dimensional path, this intentionally computes trig in the graph instead
/// of indexing a context-sized table: decode coordinates are physical KV length
/// plus a signed per-sequence delta and therefore are not bounded by the KV
/// table's index range.
fn mrope_cos_sin(b: &mut Builder, c: &Config, positions: &Val, n: usize) -> (Val, Val) {
    assert_eq!(positions.ty.elt, "i32");
    assert_eq!(positions.ty.shape, vec![3, n]);
    let selector =
        mrope_axis_selector(c).unwrap_or_else(|error| panic!("invalid M-RoPE config: {error}"));
    let axes: Vec<Val> = (0..3)
        .map(|axis| {
            let row = b.slice(positions, &[(axis, axis + 1), (0, n)]);
            b.reshape(&row, vec![n])
        })
        .collect();
    let columns: Vec<Val> = selector
        .into_iter()
        .map(|axis| b.broadcast(&axes[axis], &[0], vec![n, 1]))
        .collect();
    let mut columns = columns.into_iter();
    let mut selected = columns.next().expect("positive M-RoPE rotary width");
    for column in columns {
        selected = b.concatenate(&selected, &column, 1);
    }
    let selected = b.convert(&selected, "f32");
    let inv = rope::inv_freq(c)
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let inv = b.const_tensor_f32(&inv, vec![c.rotary_width() / 2]);
    let inv = b.broadcast(&inv, &[1], vec![n, c.rotary_width() / 2]);
    let freqs = b.multiply(&selected, &inv);
    let angles = b.concatenate(&freqs, &freqs, 1);
    (b.cosine(&angles), b.sine(&angles))
}

/// The core RoPE rotation on x:[N, heads, rd] with per-row cos/sin [N, rd].
/// Half-split or interleaved (issue #498). Byte-identical to the inlined
/// half-split for the Llama family.
#[allow(clippy::too_many_arguments)]
fn rotate_seq(
    b: &mut Builder,
    c: &Config,
    x: &Val,
    cos: &Val,
    sin: &Val,
    n: usize,
    heads: usize,
    rd: usize,
) -> Val {
    let cos_b = b.broadcast(cos, &[0, 2], vec![n, heads, rd]); // [N,rd] -> [N,heads,rd]
    let sin_b = b.broadcast(sin, &[0, 2], vec![n, heads, rd]);
    let xc = b.multiply(x, &cos_b);
    let rh = if c.rope_interleaved {
        let xr = b.reshape(x, vec![n, heads, rd / 2, 2]);
        let even = b.slice(&xr, &[(0, n), (0, heads), (0, rd / 2), (0, 1)]);
        let odd = b.slice(&xr, &[(0, n), (0, heads), (0, rd / 2), (1, 2)]);
        let neg_odd = b.negate(&odd);
        let st = b.concatenate(&neg_odd, &even, 3);
        b.reshape(&st, vec![n, heads, rd])
    } else {
        let half = rd / 2;
        let x1 = b.slice(x, &[(0, n), (0, heads), (0, half)]);
        let x2 = b.slice(x, &[(0, n), (0, heads), (half, rd)]);
        let nx2 = b.negate(&x2);
        b.concatenate(&nx2, &x1, 2)
    };
    let rs = b.multiply(&rh, &sin_b);
    b.add(&xc, &rs)
}

/// Emit the complete prefill module text. With `sample`, the graph ends in an
/// on-device argmax and returns the first token id (`tensor<i32>`); otherwise it
/// returns the raw `[V]` logits at `real_len-1`.
pub fn emit_prefill(c: &Config, sample: bool) -> String {
    emit_prefill_with(c, sample, precision_from_env())
}

pub fn emit_prefill_with(c: &Config, sample: bool, precision: Precision) -> String {
    if let Some(chunk) = c.prefill_plan(PrefillEntry::Tokens).chunk() {
        return prefill_chunk::emit_tokens(c, chunk, sample, precision);
    }
    emit_prefill_module(c, sample, precision, PrefillInputKind::Tokens, false)
}

/// Emit the distinct prefill-from-embeddings StableHLO module at the ambient
/// precision. The input hidden states are already post-token-embedding-scale;
/// this entry performs neither a token gather nor [`scale_embedding`].
pub(crate) fn emit_prefill_embeddings(c: &Config, sample: bool) -> Result<String, String> {
    emit_prefill_embeddings_with(c, sample, precision_from_env())
}

/// Emit `prefill_embeddings.main` at an explicit contraction precision.
///
/// A recurrent-state config is an `Err` (issue #3338): the embeddings entry has
/// no state contract.
pub(crate) fn emit_prefill_embeddings_with(
    c: &Config,
    sample: bool,
    precision: Precision,
) -> Result<String, String> {
    c.reject_recurrent("embeddings prefill")?;
    c.reject_per_layer_input("embeddings prefill")?;
    if let Some(chunk) = c.prefill_plan(PrefillEntry::Embeddings).chunk() {
        return Ok(prefill_chunk::emit_embeddings(c, chunk, precision));
    }
    Ok(emit_prefill_module(
        c,
        sample,
        precision,
        PrefillInputKind::Embeddings,
        false,
    ))
}

/// Emit the optional sparse DeepStack embeddings-prefill entry.
///
/// DeepStack additions occur immediately after each selected language layer,
/// matching the MLX Qwen3-VL reference path. The ordinary embeddings entry
/// remains a distinct module with its original schema.
pub(crate) fn emit_prefill_embeddings_deepstack_with(
    c: &Config,
    sample: bool,
    precision: Precision,
) -> Result<String, String> {
    c.reject_recurrent("DeepStack embeddings prefill")?;
    c.reject_per_layer_input("DeepStack embeddings prefill")?;
    c.deepstack
        .as_ref()
        .expect("DeepStack prefill requires a declared schema")
        .validate(c.n_layers, c.context_capacity)
        .expect("invalid DeepStack schema");
    Ok(emit_prefill_module(
        c,
        sample,
        precision,
        PrefillInputKind::DeepStack,
        false,
    ))
}

/// Emit the full DeepStack prefill plus post-hook hidden states for oracle tests.
///
/// This uses the production layer loop and residual hook but remains a diagnostic
/// module that is never loaded into a serving session.
pub(crate) fn emit_prefill_embeddings_deepstack_diagnostics_with(
    c: &Config,
    precision: Precision,
) -> Result<String, String> {
    c.reject_recurrent("DeepStack diagnostics prefill")?;
    c.reject_per_layer_input("DeepStack diagnostics prefill")?;
    c.deepstack
        .as_ref()
        .expect("DeepStack diagnostics require a declared schema")
        .validate(c.n_layers, c.context_capacity)
        .expect("invalid DeepStack schema");
    Ok(emit_prefill_module(
        c,
        false,
        precision,
        PrefillInputKind::DeepStack,
        true,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_deepstack_after_layer(
    b: &mut Builder,
    schema: &DeepStackConfig,
    layer_index: usize,
    hidden: &Val,
    visual_positions: &Val,
    layer_features: &Val,
    layer_indices: &Val,
    actual_layer_count: &Val,
    actual_visual_count: &Val,
) -> Val {
    let Some(payload_index) = schema
        .target_layer_indices
        .iter()
        .position(|&configured_layer| configured_layer == layer_index)
    else {
        return hidden.clone();
    };
    let lp = hidden.ty.shape[0];
    let hidden_size = hidden.ty.shape[1];
    let max_visual = schema.max_visual_positions;

    let row_indices = b.iota(lp);
    let row_matrix = b.broadcast(&row_indices, &[0], vec![lp, max_visual]);
    let positions_matrix = b.broadcast(visual_positions, &[1], vec![lp, max_visual]);
    let position_matches = b.compare("EQ", &row_matrix, &positions_matrix, "SIGNED");

    let visual_indices = b.iota(max_visual);
    let visual_limit = b.broadcast(actual_visual_count, &[], vec![max_visual]);
    let visual_active = b.compare("LT", &visual_indices, &visual_limit, "SIGNED");
    let visual_active = b.broadcast(&visual_active, &[1], vec![lp, max_visual]);
    let position_matches = b.and(&position_matches, &visual_active);

    let zero = b.const_f32(0.0);
    let zero_rows = b.broadcast(&zero, &[], vec![lp, max_visual, hidden_size]);
    let payload_layer = b.slice(layer_indices, &[(payload_index, payload_index + 1)]);
    let payload_layer = b.reshape(&payload_layer, vec![]);
    let expected_layer = b.const_i32(layer_index as i32);
    let layer_matches = b.compare("EQ", &payload_layer, &expected_layer, "SIGNED");
    let payload_slot = b.const_i32(payload_index as i32);
    let slot_active = b.compare("LT", &payload_slot, actual_layer_count, "SIGNED");
    let layer_active = b.and(&layer_matches, &slot_active);
    let layer_active = b.broadcast(&layer_active, &[], vec![lp, max_visual]);
    let active_positions = b.and(&position_matches, &layer_active);
    let active_positions = b.broadcast(
        &active_positions,
        &[0, 1],
        vec![lp, max_visual, hidden_size],
    );

    let features = b.slice(
        layer_features,
        &[
            (payload_index, payload_index + 1),
            (0, max_visual),
            (0, hidden_size),
        ],
    );
    let features = b.reshape(&features, vec![max_visual, hidden_size]);
    let features = b.broadcast(&features, &[1, 2], vec![lp, max_visual, hidden_size]);
    let selected = b.select(&active_positions, &features, &zero_rows);
    let delta = b.reduce_add(&selected, 1, &zero);
    b.add(hidden, &delta)
}

/// The sliding-window band an embeddings prefill intersects with the caller's
/// bias on sliding layers. Every windowed config gets it, including one whose
/// caller supplies the authoritative mask: the Gemma 3 VLM bias is causal plus
/// image blocks, and transformers bands it on sliding layers (#2781).
fn embeddings_prefill_local_window(c: &Config) -> Option<usize> {
    c.sliding_window
}

/// The windowed layers' `[Lp, Lp]` mask over an embeddings / DeepStack
/// prefill's caller-supplied base bias (positions `0..Lp`).
fn embeddings_prefill_window_mask(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    cmask: &Val,
    lp: usize,
) -> Option<Val> {
    let window = c.attn_window()?;
    let irow = b.iota(lp);
    let row = b.broadcast(&irow, &[0], vec![lp, lp]);
    let jcol = b.iota(lp);
    let col = b.broadcast(&jcol, &[1], vec![lp, lp]);
    match window {
        AttnWindow::Sliding(_) => {
            // The original op order: the window constant before the negs.
            let w = embeddings_prefill_local_window(c)?;
            let wc = b.const_i32(w as i32);
            let wb = b.broadcast(&wc, &[], vec![lp, lp]);
            let age = b.subtract(&row, &col);
            let within = b.compare("LT", &age, &wb, "SIGNED");
            let negs = b.broadcast(&k.neg_big, &[], vec![lp, lp]);
            Some(b.select(&within, cmask, &negs))
        }
        AttnWindow::Chunked(_) => {
            let negs = b.broadcast(&k.neg_big, &[], vec![lp, lp]);
            windowed_mask(b, c, &row, &col, cmask, &negs)
        }
    }
}

/// The `[rows, d]` RoPE cos / sin of a prefill's positions, and the local-base
/// pair the sliding layers of a dual-RoPE config (Gemma3 / OLMo3) read.
fn prefill_rope(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    positions: &Val,
    rows: usize,
) -> (Val, Val, Option<Val>, Option<Val>) {
    if c.uses_mrope() {
        let (cos, sin) = mrope_cos_sin(b, c, positions, rows);
        return (cos, sin, None, None);
    }
    let pos_idx = b.reshape(positions, vec![rows, 1]);
    let cos = b.gather(k.cos_table(), &pos_idx); // [Lp, d]
    let sin = b.gather(k.sin_table(), &pos_idx); // [Lp, d]
    let (cos_local, sin_local) = match (&k.cos_local, &k.sin_local) {
        (Some(ct), Some(st)) => (Some(b.gather(ct, &pos_idx)), Some(b.gather(st, &pos_idx))),
        _ => (None, None),
    };
    (cos, sin, cos_local, sin_local)
}

fn emit_prefill_module(
    c: &Config,
    sample: bool,
    precision: Precision,
    input_kind: PrefillInputKind,
    capture_deepstack_states: bool,
) -> String {
    assert!(
        !capture_deepstack_states || matches!(input_kind, PrefillInputKind::DeepStack),
        "post-hook state capture is only valid for DeepStack prefill"
    );
    let lp = c.context_capacity;
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout);
    let (mut decls, a) = build_prefill_arg_schema(&mut b, c, lp, input_kind);
    let w = &a.weights;
    // Recurrent state inputs follow `real_len`, one per state tensor at its
    // per-sequence shape (issue #3338). Only the token entry threads state; the
    // embeddings entries reject recurrent configs before reaching here.
    assert!(
        matches!(input_kind, PrefillInputKind::Tokens) || !c.has_recurrent_state(),
        "only the token prefill threads recurrent state"
    );
    let mut next_arg = decls.len();
    let state_in = recurrent::take_state_args(&mut decls, &mut next_arg, c);
    let has_kv = c.has_kv_cache();
    let k = emit_consts(&mut b, c);

    let h = c.hidden;
    let d = c.cache_dim();
    let nkv = c.cache_heads();

    // --- input head ---
    // Token prefill gathers + applies the architecture's embedding scale. The
    // embeddings entry consumes already-merged, post-scale hidden states as-is.
    let mut x = match &a.input {
        PrefillInput::Tokens(tokens) => {
            let tok_idx = b.reshape(tokens, vec![lp, 1]);
            let emb = b.gather(&w.embed, &tok_idx); // [Lp, H]
            scale_embedding(&mut b, c, emb, vec![lp, h])
        }
        PrefillInput::Embeddings { hidden, .. } => hidden.clone(),
        PrefillInput::DeepStack(deepstack) => deepstack.hidden.clone(),
    };
    // The prompt's per-layer input embeddings (#4234), `[Lp, layers, width]`.
    // They are a function of the token ids, so only the token entry has
    // them; the embeddings entries refuse a per-layer-input config.
    let ple = match (&w.ple, &a.input) {
        (Some(ple), PrefillInput::Tokens(tokens)) => Some(ple_core::emit_input_head(
            &mut b, c, &k, ple, tokens, &x, lp,
        )),
        _ => None,
    };

    // --- shared position preparation ---
    // An attention-free config reads neither RoPE nor a mask; its `Prefill`
    // layout carries unread scalar placeholders instead.
    let (cos, sin, cos_local, sin_local) = if !has_kv {
        (k.zero.clone(), k.zero.clone(), None, None)
    } else {
        prefill_rope(&mut b, c, &k, &a.positions, lp)
    };

    // --- attention-bias preparation ---
    // Token prefill retains the exact internal causal-mask construction. The
    // embeddings entry uses the caller's canonical f32 additive bias directly.
    // For a sliding architecture, the local-layer window is intersected with
    // either base mask, preserving the architecture invariant without changing
    // multimodal/global visibility.
    let (cmask, cmask_local) = match &a.input {
        PrefillInput::Tokens(_) if !has_kv => (k.zero.clone(), None),
        PrefillInput::Tokens(_) => token_prefill_masks(&mut b, c, &k, lp),
        PrefillInput::Embeddings { attention_bias, .. } => {
            let cmask = attention_bias.clone();
            let cmask_local = embeddings_prefill_window_mask(&mut b, c, &k, &cmask, lp);
            (cmask, cmask_local)
        }
        PrefillInput::DeepStack(deepstack) => {
            let cmask = deepstack.attention_bias.clone();
            let cmask_local = embeddings_prefill_window_mask(&mut b, c, &k, &cmask, lp);
            (cmask, cmask_local)
        }
    };

    let layout = AttnLayout::Prefill {
        lp,
        adapter_mode: a.adapter_mode.clone(),
        cos,
        sin,
        cos_local,
        sin_local,
        mask: cmask,
        mask_local: cmask_local,
        qscale: temperature_qscale(&mut b, c, &a.positions, has_kv),
        past: None,
    };

    // caches start as zeros; prefill writes the [0:Lp] block and returns them
    let (mut kcache, mut vcache) = if has_kv {
        (
            b.broadcast(&k.zero, &[], vec![c.attn_layer_count(), lp, nkv, d]),
            b.broadcast(&k.zero, &[], vec![c.attn_layer_count(), lp, nkv, d]),
        )
    } else {
        (k.zero.clone(), k.zero.clone())
    };
    let mut state = RecurrentLayers::split(&mut b, c, &state_in, Some(a.real_len.clone()));
    let mut deepstack_states: Option<Val> = None;

    for visit in c.layer_visits() {
        let li = visit.layer;
        let lw = &w.layers[li];
        // Full transformer layer, shared with the single / ragged graphs.
        x = emit_transformer_layer(
            &mut b,
            c,
            &k,
            lw,
            &visit,
            &x,
            &layout,
            &mut kcache,
            &mut vcache,
            &mut state,
            ple.as_ref(),
        );
        if let (Some(schema), PrefillInput::DeepStack(deepstack)) = (&c.deepstack, &a.input) {
            x = apply_deepstack_after_layer(
                &mut b,
                schema,
                li,
                &x,
                &deepstack.visual_positions,
                &deepstack.layer_features,
                &deepstack.layer_indices,
                &deepstack.actual_layer_count,
                &deepstack.actual_visual_count,
            );
            if capture_deepstack_states && schema.target_layer_indices.contains(&li) {
                let state = b.reshape(&x, vec![1, lp, h]);
                deepstack_states = Some(match deepstack_states {
                    Some(previous) => b.concatenate(&previous, &state, 0),
                    None => state,
                });
            }
        }
        if visit.norm_after {
            x = emit_final_norm(
                &mut b,
                c,
                &k,
                &layout,
                &x,
                &w.final_norm,
                &w.final_norm_bias,
            );
        }
    }

    // --- tail: final norm (+ LayerNorm bias), take the row at real_len-1, LM head
    // (tied embed or untied lm_head), then the arch's final logit scaling ---
    let xf = emit_final_norm(
        &mut b,
        c,
        &k,
        &layout,
        &x,
        &w.final_norm,
        &w.final_norm_bias,
    ); // [Lp, H]
    let one_i = b.const_i32(1);
    let last_idx = b.subtract(&a.real_len, &one_i); // real_len - 1
    let last_row = b.dynamic_slice(&xf, &[&last_idx, &k.c0], vec![1, h]); // [1, H]
    let last = b.reshape(&last_row, vec![h]); // [H]
    let logits = b.linear_proj(&last, head_weight(&w.embed, &w.lm_head)); // [V]
    let logits = apply_logit_scale(&mut b, c, logits);
    let (out_val, out_ty) = if sample {
        let tok = b.argmax(&logits);
        (tok.name, Ty::scalar("i32").render())
    } else {
        (logits.name, Ty::f32(vec![c.vocab]).render())
    };

    let sig = render_signature(&decls);
    let cache_ty = Ty::f32(vec![
        c.attn_layer_count(),
        lp,
        c.cache_heads(),
        c.cache_dim(),
    ])
    .render();
    let module_name = match (input_kind, capture_deepstack_states) {
        (PrefillInputKind::DeepStack, true) => "prefill_embeddings_deepstack_diagnostics",
        (PrefillInputKind::Tokens, false) => "prefill",
        (PrefillInputKind::Embeddings, false) => "prefill_embeddings",
        (PrefillInputKind::DeepStack, false) => "prefill_embeddings_deepstack",
        _ => unreachable!("diagnostic capture requires DeepStack"),
    };
    if let Some(states) = deepstack_states {
        let state_ty = states.ty.render();
        format!(
            "module @{module_name} {{\n  func.func public @main({sig}) -> ({out_ty}, {cache_ty}, {cache_ty}, {state_ty}) {{\n{body}    return {l}, {kc}, {vc}, {states} : {out_ty}, {cache_ty}, {cache_ty}, {state_ty}\n  }}\n}}\n",
            body = b.body(),
            l = out_val,
            kc = kcache.name,
            vc = vcache.name,
            states = states.name,
        )
    } else if !has_kv || !state_in.is_empty() {
        // Issue #3338: the KV caches only when the model has attention, then
        // one result per state tensor in `Config::state_tensors` order.
        let mut results = vec![(out_val, out_ty)];
        if has_kv {
            results.push((kcache.name.clone(), cache_ty.clone()));
            results.push((vcache.name.clone(), cache_ty.clone()));
        }
        for value in state.join(&mut b, &state_in) {
            results.push((value.name.clone(), value.ty.render()));
        }
        let (names, tys): (Vec<String>, Vec<String>) = results.into_iter().unzip();
        let tys = tys.join(", ");
        format!(
            "module @{module_name} {{\n  func.func public @main({sig}) -> ({tys}) {{\n{body}    return {names} : {tys}\n  }}\n}}\n",
            body = b.body(),
            names = names.join(", "),
        )
    } else {
        format!(
            "module @{module_name} {{\n  func.func public @main({sig}) -> ({out_ty}, {cache_ty}, {cache_ty}) {{\n{body}    return {l}, {kc}, {vc} : {out_ty}, {cache_ty}, {cache_ty}\n  }}\n}}\n",
            body = b.body(),
            l = out_val,
            kc = kcache.name,
            vc = vcache.name,
        )
    }
}

// ===========================================================================
// MoE FFN block probe (issue #500): a standalone module for the execution check
// ===========================================================================
//
// `main(moe weights..., hn[N, H]) -> out[N, H]` runs ONLY the MoE FFN block
// ([`moe::moe_block`]) on an already-normed hidden `hn`, with no attention, no
// pre-norm, and no residual, so an out-of-crate check (spike/openxla/moe_oracle.py)
// can compile it with IREE and compare it directly to an HF MoE block's fp32
// forward. Isolating the block makes the routing / dispatch math the only variable,
// so the execution check proves it without needing a full model or a real
// (unsupported-attention) MoE checkpoint. The arg order is the per-layer MoE order
// `take_moe_weights` / `weight_specs` share, so the probe doubles as a check that
// the emitted expert-arg schema is what the loader feeds.

/// Emit the MoE FFN block probe for `c` over `n` input rows (default precision).
pub(crate) fn emit_moe_probe(c: &Config, n: usize) -> String {
    emit_moe_probe_with(c, n, precision_from_env())
}

/// Emit the MoE FFN block probe at an explicit contraction precision. The f32
/// bank always takes the masked-dense dispatch; a packed bank (issue #3585) takes
/// the prefill (chunked masked-dense) dispatch here, and
/// [`emit_moe_probe_dispatch`] selects the decode one.
pub(crate) fn emit_moe_probe_with(c: &Config, n: usize, precision: Precision) -> String {
    emit_moe_probe_dispatch(c, n, precision, MoeDispatch::Prefill { chunk: None })
}

/// Emit the MoE FFN block probe with an explicit packed-bank dispatch.
pub(crate) fn emit_moe_probe_dispatch(
    c: &Config,
    n: usize,
    precision: Precision,
    dispatch: MoeDispatch,
) -> String {
    let m = c
        .moe
        .as_ref()
        .expect("emit_moe_probe requires a MoE config");
    let h = c.hidden;

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;
    // The expert bank in the canonical per-layer MoE arg order, then the input.
    let mw = take_moe_weights(&mut decls, &mut idx, c, 0);
    let hn = take_arg(&mut decls, &mut idx, Ty::f32(vec![n, h]), "hn".into());

    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout);
    let k = emit_consts(&mut b, c);
    let out = moe::moe_block(&mut b, c, m, &mw, &k, &hn, None, n, dispatch);

    let sig = render_signature(&decls);
    let out_ty = Ty::f32(vec![n, h]).render();
    format!(
        "module @moe_probe {{\n  func.func public @main({sig}) -> {out_ty} {{\n{body}    return {o} : {out_ty}\n  }}\n}}\n",
        sig = sig,
        out_ty = out_ty,
        body = b.body(),
        o = out.name,
    )
}

// ===========================================================================
// SSM mixer probe (issue #3337): one Mamba2 mixer layer for the execution check
// ===========================================================================
//
// `main(mixer weights..., x, [real_len,] h0, conv0) -> (y, h_T, conv_tail)` runs
// ONE Mamba2 mixer layer ([`ssm::mamba2_mixer_prefill`] or
// [`ssm::mamba2_mixer_step`]) with no norm or residual around it, so
// `spike/openxla/ssm_oracle.py` can compare it directly to HF
// `Mamba2Mixer.torch_forward` in fp32. The weight order is the `Mamba2MixerW`
// field order; optional biases appear only when the config enables them.

/// Which mixer form the SSM probe emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeMode {
    /// One decode step over `t` batch rows: `x [t, hidden]`, `h0 [t, H, P, N]`,
    /// `conv0 [t, K-1, C]`.
    Decode,
    /// A padded prompt of `t` rows: `x [t, hidden]`, `real_len`, `h0 [H, P, N]`,
    /// `conv0 [K-1, C]`.
    Prefill,
}

/// Emit the SSM mixer probe with the chosen prefill form at the env precision.
/// `hidden` is the model width the in_proj reads and the out_proj writes.
pub(crate) fn emit_ssm_probe(c: &SsmConfig, hidden: usize, t: usize, mode: ProbeMode) -> String {
    emit_ssm_probe_with(
        c,
        hidden,
        t,
        mode,
        SsmPrefillForm::ChunkedSsd,
        precision_from_env(),
    )
}

/// Emit the SSM mixer probe with an explicit prefill form and precision.
pub(crate) fn emit_ssm_probe_with(
    c: &SsmConfig,
    hidden: usize,
    t: usize,
    mode: ProbeMode,
    form: SsmPrefillForm,
    precision: Precision,
) -> String {
    if let Err(error) = c.validate() {
        panic!("emit_ssm_probe: {error}");
    }
    // Zero rows would divide the chunk count by zero inside the scan.
    assert!(
        t > 0 && hidden > 0,
        "emit_ssm_probe: rows and hidden must be positive (rows={t}, hidden={hidden})"
    );
    let (hh, p, n, k, cd, di) = (
        c.n_heads,
        c.head_dim,
        c.state_size,
        c.conv_kernel,
        c.conv_dim,
        c.d_inner(),
    );
    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;
    let mut arg = |shape: Vec<usize>, name: &str| {
        take_arg(&mut decls, &mut idx, Ty::f32(shape), format!("ssm.{name}"))
    };
    let in_proj = arg(vec![c.in_proj_dim(), hidden], "in_proj");
    let in_proj_b = c.use_bias.then(|| arg(vec![c.in_proj_dim()], "in_proj_b"));
    let conv_w = arg(vec![cd, 1, k], "conv_w");
    let conv_b = c.use_conv_bias.then(|| arg(vec![cd], "conv_b"));
    let w = match c.kind {
        SsmKind::Mamba2 => {
            let dt_bias = arg(vec![hh], "dt_bias");
            let a_log = arg(vec![hh], "a_log");
            let d = arg(vec![hh], "d");
            let norm_w = arg(vec![di], "norm_w");
            let out_proj = arg(vec![hidden, di], "out_proj");
            let out_proj_b = c.use_bias.then(|| arg(vec![hidden], "out_proj_b"));
            SsmMixerW::Mamba2(Mamba2MixerW {
                in_proj,
                in_proj_b,
                conv_w,
                conv_b,
                dt_bias,
                a_log,
                d,
                norm_w: Some(norm_w),
                falcon: None,
                out_proj,
                out_proj_b,
            })
        }
        SsmKind::Mamba1 { dt_rank, bcdt_norm } => {
            let x_proj = arg(vec![dt_rank + 2 * n, di], "x_proj");
            let dt_proj = arg(vec![di, dt_rank], "dt_proj");
            let dt_proj_b = arg(vec![di], "dt_proj_b");
            let a_log = arg(vec![di, n], "a_log");
            let d = arg(vec![di], "d");
            let bcdt_norm_w = (bcdt_norm == BcdtNorm::Weighted).then(|| BcdtNormW {
                dt: arg(vec![dt_rank], "dt_norm_w"),
                b: arg(vec![n], "b_norm_w"),
                c: arg(vec![n], "c_norm_w"),
            });
            let out_proj = arg(vec![hidden, di], "out_proj");
            let out_proj_b = c.use_bias.then(|| arg(vec![hidden], "out_proj_b"));
            SsmMixerW::Mamba1(Mamba1MixerW {
                in_proj,
                in_proj_b,
                conv_w,
                conv_b,
                x_proj,
                dt_proj,
                dt_proj_b,
                a_log,
                d,
                out_proj,
                out_proj_b,
                bcdt_norm_w,
            })
        }
        SsmKind::Plamo2 { dt_rank } => SsmMixerW::Plamo2(ssm::Plamo2MixerW {
            in_proj,
            conv_w,
            bcdt_proj: arg(vec![2 * n + dt_rank, di], "bcdt_proj"),
            dt_proj: arg(vec![hh, dt_rank], "dt_proj"),
            dt_norm: arg(vec![dt_rank], "dt_norm"),
            b_norm: arg(vec![n], "b_norm"),
            c_norm: arg(vec![n], "c_norm"),
            a_log: arg(vec![hh], "a_log"),
            d: arg(vec![hh], "d"),
            dt_bias: arg(vec![hh], "dt_bias"),
            out_proj: arg(vec![hidden, di], "out_proj"),
        }),
    };
    let x = arg(vec![t, hidden], "x");

    let mut b = Builder::new().with_precision(precision);
    let (y, h_t, tail) = match mode {
        ProbeMode::Prefill => {
            let real_len = take_arg(
                &mut decls,
                &mut idx,
                Ty::scalar("i32"),
                "ssm.real_len".into(),
            );
            let h_shape = match c.kind {
                SsmKind::Mamba2 | SsmKind::Plamo2 { .. } => vec![hh, p, n],
                SsmKind::Mamba1 { .. } => vec![di, n],
            };
            let h0 = take_arg(&mut decls, &mut idx, Ty::f32(h_shape), "ssm.h0".into());
            let conv0 = take_arg(
                &mut decls,
                &mut idx,
                Ty::f32(vec![k - 1, cd]),
                "ssm.conv0".into(),
            );
            match &w {
                SsmMixerW::Mamba2(w) => {
                    ssm::mamba2_mixer_prefill_form(&mut b, c, form, w, &x, &real_len, &h0, &conv0)
                }
                SsmMixerW::Mamba1(w) => {
                    ssm::mamba1_mixer_prefill(&mut b, c, w, &x, &real_len, &h0, &conv0)
                }
                SsmMixerW::Plamo2(w) => {
                    ssm::plamo2_mixer_prefill(&mut b, c, w, &x, &real_len, &h0, &conv0)
                }
                SsmMixerW::RgLru(_) | SsmMixerW::ShortConv(_) => {
                    unreachable!("the SSM probe emits Mamba mixers only")
                }
            }
        }
        ProbeMode::Decode => {
            let (h_ty, conv_ty) = ssm::ssm_state_types(c, t);
            let h = take_arg(&mut decls, &mut idx, h_ty, "ssm.h0".into());
            let conv = take_arg(&mut decls, &mut idx, conv_ty, "ssm.conv0".into());
            let (y, st) = match &w {
                SsmMixerW::Mamba2(w) => {
                    ssm::mamba2_mixer_step(&mut b, c, w, &x, &SsmLayerState { h, conv })
                }
                SsmMixerW::Mamba1(w) => {
                    ssm::mamba1_mixer_step(&mut b, c, w, &x, &SsmLayerState { h, conv })
                }
                SsmMixerW::Plamo2(w) => {
                    ssm::plamo2_mixer_step(&mut b, c, w, &x, &SsmLayerState { h, conv })
                }
                SsmMixerW::RgLru(_) | SsmMixerW::ShortConv(_) => {
                    unreachable!("the SSM probe emits Mamba mixers only")
                }
            };
            (y, st.h, st.conv)
        }
    };
    let tys = [&y, &h_t, &tail].map(|v| v.ty.render());
    format!(
        "module @ssm_probe {{\n  func.func public @main({sig}) -> ({outs}) {{\n{body}    return {y}, {h}, {tail} : {outs}\n  }}\n}}\n",
        sig = render_signature(&decls),
        outs = tys.join(", "),
        body = b.body(),
        y = y.name,
        h = h_t.name,
        tail = tail.name,
    )
}

// ===========================================================================
// Gated delta-rule probe (issue #3352)
// ===========================================================================
//
// `main(q, k, v, g, beta, [real_len,] s) -> (o, s')` runs ONLY the delta-rule
// primitive ([`delta::delta_step`] or [`delta::delta_prefill`]), so
// `spike/openxla/delta_oracle.py` can compile it with IREE and compare it
// directly to HF `torch_recurrent_gated_delta_rule` /
// `torch_chunk_gated_delta_rule` in fp32. The primitive has no weights; the
// activation order is q, k, v, gate, beta, then the state, with `real_len`
// between beta and the state on the prefill form.

/// Append one f32 delta-probe argument and return its handle.
fn delta_probe_arg(
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    shape: Vec<usize>,
    name: &str,
) -> Val {
    take_arg(decls, idx, Ty::f32(shape), format!("delta.{name}"))
}

/// Emit the delta-rule probe at the HF fp32 gate's precision.
pub(crate) fn emit_delta_probe(c: &DeltaConfig, t: usize, mode: ProbeMode) -> String {
    emit_delta_probe_with(c, t, mode, Precision::F32)
}

/// Emit the delta-rule probe at an explicit contraction precision.
pub(crate) fn emit_delta_probe_with(
    c: &DeltaConfig,
    t: usize,
    mode: ProbeMode,
    precision: Precision,
) -> String {
    if let Err(error) = c.validate() {
        panic!("emit_delta_probe: {error}");
    }
    assert!(t > 0, "emit_delta_probe: rows must be positive (rows={t})");
    let (hv, dk, dv) = (c.n_v_heads, c.head_k_dim, c.head_v_dim);

    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;
    // The auxiliary probe ABI requires at least one resident weight. The
    // primitive itself is weightless, so this `[1]` slot is carried unused.
    let _unit = delta_probe_arg(&mut decls, &mut idx, vec![1], "unit");
    let q = delta_probe_arg(&mut decls, &mut idx, vec![t, hv, dk], "q");
    let k = delta_probe_arg(&mut decls, &mut idx, vec![t, hv, dk], "k");
    let v = delta_probe_arg(&mut decls, &mut idx, vec![t, hv, dv], "v");
    let g = delta_probe_arg(&mut decls, &mut idx, c.gate_shape(t), "g");
    let beta = delta_probe_arg(&mut decls, &mut idx, vec![t, hv], "beta");

    let mut b = Builder::new().with_precision(precision);
    let (o, state) = match mode {
        ProbeMode::Decode => {
            let s = delta_probe_arg(&mut decls, &mut idx, vec![t, hv, dk, dv], "s0");
            delta::delta_step(&mut b, c, &q, &k, &v, &g, &beta, &s)
        }
        ProbeMode::Prefill => {
            let real_len = take_arg(
                &mut decls,
                &mut idx,
                Ty::scalar("i32"),
                "delta.real_len".into(),
            );
            let s0 = delta_probe_arg(&mut decls, &mut idx, vec![hv, dk, dv], "s0");
            delta::delta_prefill(&mut b, c, &q, &k, &v, &g, &beta, &s0, &real_len)
        }
    };
    let tys = [&o, &state].map(|value| value.ty.render());
    format!(
        "module @delta_probe {{\n  func.func public @main({sig}) -> ({outs}) {{\n{body}    return {o}, {s} : {outs}\n  }}\n}}\n",
        sig = render_signature(&decls),
        outs = tys.join(", "),
        body = b.body(),
        o = o.name,
        s = state.name,
    )
}

#[cfg(test)]
mod gemma3_vlm_mask_tests {
    use super::*;

    #[test]
    fn authoritative_embeddings_mask_keeps_the_sliding_window_band() {
        let mut config = Config::llama_3_2_1b();
        config.sliding_window = Some(4096);
        assert_eq!(embeddings_prefill_local_window(&config), Some(4096));
        // Gemma 3 VLM: the caller's bias is causal plus image blocks, and
        // transformers intersects it with the window on sliding layers, so
        // the authoritative-mask flag must not drop the band (#2781).
        config.embeddings_prefill_uses_authoritative_mask = true;
        assert_eq!(embeddings_prefill_local_window(&config), Some(4096));
        assert!(
            config.is_sliding_layer(0),
            "the token-prefill/decode layer schedule must remain windowed"
        );
        config.sliding_window = None;
        assert_eq!(embeddings_prefill_local_window(&config), None);
    }
}
