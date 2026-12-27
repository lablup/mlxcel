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

//! Widen safetensors weight bytes to f32 (the dtype the emitted StableHLO graphs
//! take), for the IREE loader (issue #449 M3 Stage 2d). bf16 and f16 are the
//! common checkpoint dtypes; f32 is a passthrough. Every conversion is exact
//! (f32 represents every bf16/f16 value), so the widened weights match HF's own
//! f32 cast, which the token-exact oracle gate depends on.
//!
//! This module also owns [`weight_specs`], the per-architecture checkpoint-weight
//! order the IREE loader (`iree.rs`) reads (issue #498), kept here (not in the
//! feature-gated `iree.rs`) so it is unit-tested without the IREE runtime and stays
//! in lock-step with the emitter's arg order (`emitter::model::take_layer_weights`).

use crate::emitter::{
    Config, ExpertBank, ExpertSlot, MixerKind, MoeConfig, MoeScoring, ProjectionLayout,
    SharedExpertLayout, packed_spec_biases,
};

/// One checkpoint weight the loader reads, in the emitter's arg order. Most are a
/// whole safetensors tensor; a Phi3 checkpoint fuses q/k/v into one `qkv_proj` and
/// gate/up into one `gate_up_proj`, so the loader takes a row-slice of the fused
/// tensor for each of the emitter's separate `wq`/`wk`/`wv`/`gate`/`up` args.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WeightSpec {
    /// Load the whole checkpoint tensor `name` (widened to f32, an MLX-quantized
    /// U32 tensor dequantized to f32).
    Whole(String),
    /// Load the whole checkpoint tensor `name` for a linear projection the emitter
    /// took via `take_weight` (issue #572). Widened to f32 like [`WeightSpec::Whole`],
    /// but the loader packs it to an f16 resident buffer when the f16 GPU path is
    /// active (`Config::supports_f16_resident` + f16 precision), matching the emitter's
    /// f16 weight arg; otherwise it uploads f32, byte-identical to the old `Whole`.
    /// Kept distinct from `Whole` (embed / norm / lm_head), which stays f32-resident.
    Proj(String),
    /// Load rows `[start, end)` of the checkpoint tensor `name` (a fused Phi3
    /// projection, split into an emitter arg). Row-major `[out, in]`, so this is
    /// the `[start, end)` slice of the `out` axis.
    Rows {
        name: String,
        start: usize,
        end: usize,
    },
    /// Load rows `[start, end)` of every expert of a stacked `[E, rows, in]`
    /// bank as an f32 `[E, end - start, in]` (issue #4196). GraniteMoE's fused
    /// `input_linear` gate/up bank is split this way, with the rows
    /// [`mlxcel_model_spec::fused_gate_up`] names.
    ExpertRows {
        name: String,
        start: usize,
        end: usize,
    },
    /// Load elements `[start, end)` of a rank-1 tensor. Molmo v1 uses this for
    /// the bias paired with its fused `[Q|K|V]` attention projection.
    Elements {
        name: String,
        start: usize,
        end: usize,
    },
    /// Upload one part of an MLX-quantized projection as RAW bytes without
    /// dequantizing (issue #516 packed path): the packed `[out, in_packed]` U32
    /// weight, or its `[out, in/group_size]` `scales` / `biases`. The graph
    /// dequants it in-place ([`Builder::dequant_affine`]). `name` is the exact
    /// tensor (`X.weight` / `X.scales` / `X.biases`). Emitted as three consecutive
    /// specs per projection, matching the emitter's packed / scales / biases args;
    /// block-float banks have no biases and can have an NVFP4 global scale.
    QuantRaw { name: String, part: QuantPart },
    /// Load rows `[start, end)` of the checkpoint tensor `name`, widened to f32
    /// and uploaded as stored (`[end - start, in]`, never transposed or
    /// f16-resident, like [`WeightSpec::Whole`]). GraniteMoeHybrid's fused
    /// `shared_mlp.input_linear` gate/up is split this way (issue #4200).
    StoredRows {
        name: String,
        start: usize,
        end: usize,
    },
    /// Rows `[start, end)` of one [`WeightSpec::QuantRaw`] part, uploaded raw.
    /// The packed weight and its scales / biases share the `out` row axis, so
    /// a row band of a fused projection is the band of each part (issue #4200).
    QuantRawRows {
        name: String,
        part: QuantPart,
        start: usize,
        end: usize,
    },
}

/// Which part of an MLX-quantized projection a [`WeightSpec::QuantRaw`]
/// uploads (issue #516): the packed U32 weight, or its scales / biases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuantPart {
    Packed,
    Scales,
    Biases,
    /// NVFP4 f32 sidecar, one per expert, not a per-group scale.
    GlobalScale,
}

impl WeightSpec {
    /// The checkpoint tensor this spec reads from (whole, sliced, or a quant part).
    pub(crate) fn tensor_name(&self) -> &str {
        match self {
            WeightSpec::Whole(n) => n,
            WeightSpec::Proj(n) => n,
            WeightSpec::Rows { name, .. } => name,
            WeightSpec::ExpertRows { name, .. } => name,
            WeightSpec::Elements { name, .. } => name,
            WeightSpec::QuantRaw { name, .. } => name,
            WeightSpec::StoredRows { name, .. } => name,
            WeightSpec::QuantRawRows { name, .. } => name,
        }
    }

    /// The tensor and part of a raw quantized upload ([`WeightSpec::QuantRaw`]
    /// or its row band [`WeightSpec::QuantRawRows`]); `None` for every spec the
    /// loader widens.
    pub(crate) fn quant_raw_part(&self) -> Option<(&str, QuantPart)> {
        match self {
            WeightSpec::QuantRaw { name, part } | WeightSpec::QuantRawRows { name, part, .. } => {
                Some((name, *part))
            }
            _ => None,
        }
    }

    /// Whether the loader uploads this spec's 2-D checkpoint matrix transposed
    /// to `[in, out]` (issue #2859). Only the projection specs (`Proj`, `Rows`)
    /// follow the graph's layout; every other spec keeps the checkpoint layout
    /// whatever the layout, so the emitter must declare those args as stored.
    pub(crate) fn uploads_transposed(&self, layout: ProjectionLayout) -> bool {
        matches!(self, WeightSpec::Proj(_) | WeightSpec::Rows { .. })
            && matches!(layout, ProjectionLayout::InOut)
    }
}

/// The checkpoint weights the loader reads, in the emitter's exact arg order
/// (`take_lm_head` / `take_final_norm_bias` / `take_layer_weights` in
/// `emitter/model.rs`): `embed`, `norm` (+ `norm.bias` for a LayerNorm arch), then
/// — for an untied checkpoint — the LM head, then per layer `down`, `gate` (gated
/// only), `in_ln` (unless the OLMo reordered post-norm drops it), `post_ln`
/// (sequential only), `up`, `wk`, `wo`, `wq`, `wv`, then the q/k/v biases, the q/k
/// norms (Qwen3 / Gemma3 / OLMo2/3), the Gemma2/3 and OLMo2/3 feed-forward norms,
/// and finally the #498 LayerNorm biases, the `o_proj` bias, and the MLP biases.
///
/// The base tensor names come from [`weight_names::scheme_names`](crate::weight_names)
/// (issue #499): the standard HF Llama layout, or ExaOne 3.x's GPT-2-style names.
/// A dense (StarCoder2) MLP uses `c_fc`/`c_proj` and has no gate; a fused (Phi3)
/// checkpoint row-slices `qkv_proj` / `gate_up_proj` (both dense/fused deltas are
/// Llama-scheme). Byte-identical order to the pre-dense-pack loader for the Llama
/// family, and it mirrors `take_layer_weights` so the loaded buffers line up with
/// the emitted graph's args exactly.
pub(crate) fn weight_specs(cfg: &Config) -> Vec<WeightSpec> {
    weight_specs_q(cfg, cfg.packed_args && cfg.supports_packed_quant())
}

/// Push a projection weight `name` (`X.weight`) in the emitter's arg order: three
/// [`WeightSpec::QuantRaw`] parts (packed / scales / biases, from `X.weight` /
/// `X.scales` / `X.biases`) when the issue #516 packed path is active (`quant`),
/// else the single `Whole` f32 tensor (dequantized / widened at load). Mirrors
/// `take_weight` in the emitter so the loaded buffers line up with the graph's
/// 1-or-3 args per projection.
fn push_proj(out: &mut Vec<WeightSpec>, name: String, quant: bool) {
    if quant {
        for (part, name) in raw_parts(&name, true) {
            out.push(WeightSpec::QuantRaw { name, part });
        }
    } else {
        out.push(WeightSpec::Proj(name));
    }
}

/// The parts of the packed weight `name` (`X.weight`) and their tensors, in the
/// emitter's arg order. `biases` is false for a block-float weight.
fn raw_parts(name: &str, biases: bool) -> impl Iterator<Item = (QuantPart, String)> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    [
        Some((QuantPart::Packed, name.to_string())),
        Some((QuantPart::Scales, format!("{stem}.scales"))),
        biases.then(|| (QuantPart::Biases, format!("{stem}.biases"))),
    ]
    .into_iter()
    .flatten()
}

/// The checkpoint weight of each expert projection of `layer`, routed then
/// shared, in the emitter's arg order; empty for a layer without a MoE block. A
/// fused gate/up projection is listed for both of its slots. The one list
/// [`weight_specs`] uploads and the loader resolves quantization specs for
/// (issue #4298).
pub(crate) fn moe_projection_names(cfg: &Config, layer: usize) -> Vec<(ExpertSlot, String)> {
    let Some(m) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(layer)) else {
        return Vec::new();
    };
    let stem = crate::weight_names::scheme_names(cfg.weight_scheme).layer_stem;
    let p = format!("{stem}{layer}.");
    let mp = crate::weight_names::moe_tensor_prefix(&p, m.weight_prefix);
    let gated = m.expert_act.has_gate();
    let mut out = Vec::new();
    let mut push = |slot, name: String| out.push((slot, format!("{name}.weight")));
    match m.names.bank {
        ExpertBank::Stacked(bank) if gated => {
            push(ExpertSlot::Gate, format!("{mp}{bank}.gate_proj"));
            push(ExpertSlot::Up, format!("{mp}{bank}.up_proj"));
            push(ExpertSlot::Down, format!("{mp}{bank}.down_proj"));
        }
        ExpertBank::Stacked(bank) => {
            push(ExpertSlot::Up, format!("{mp}{bank}.fc1"));
            push(ExpertSlot::Down, format!("{mp}{bank}.fc2"));
        }
        ExpertBank::FusedGateUp { gate_up, down } if gated => {
            push(ExpertSlot::Gate, format!("{mp}{gate_up}"));
            push(ExpertSlot::Up, format!("{mp}{gate_up}"));
            push(ExpertSlot::Down, format!("{mp}{down}"));
        }
        ExpertBank::FusedGateUp { .. } => {
            unreachable!("a relu2 expert bank has no gate to fuse")
        }
    }
    if m.shared.is_none() {
        return out;
    }
    match m.names.shared_layout {
        // GraniteMoeHybrid's `shared_mlp` (issue #4200).
        SharedExpertLayout::LayerFusedGateUp { gate_up, down } => {
            push(ExpertSlot::SharedGate, format!("{p}{gate_up}"));
            push(ExpertSlot::SharedUp, format!("{p}{gate_up}"));
            push(ExpertSlot::SharedDown, format!("{p}{down}"));
        }
        SharedExpertLayout::Split => {
            let stem = m.names.shared.unwrap_or(if gated {
                "shared_expert"
            } else {
                "shared_experts"
            });
            if gated {
                push(ExpertSlot::SharedGate, format!("{mp}{stem}.gate_proj"));
            }
            push(ExpertSlot::SharedUp, format!("{mp}{stem}.up_proj"));
            push(ExpertSlot::SharedDown, format!("{mp}{stem}.down_proj"));
        }
    }
    out
}

/// The rows of a fused gate/up tensor that projection `slot` reads; `None`
/// when it reads a whole tensor.
fn fused_expert_rows(m: &MoeConfig, slot: ExpertSlot) -> Option<std::ops::Range<usize>> {
    let intermediate = if slot.is_shared() {
        let fused = matches!(
            m.names.shared_layout,
            SharedExpertLayout::LayerFusedGateUp { .. }
        );
        m.shared.filter(|_| fused)?.intermediate
    } else {
        matches!(m.names.bank, ExpertBank::FusedGateUp { .. }).then_some(m.intermediate)?
    };
    let rows = mlxcel_model_spec::fused_gate_up::fused_gate_up_rows(intermediate);
    match slot {
        ExpertSlot::Gate | ExpertSlot::SharedGate => Some(rows.gate),
        ExpertSlot::Up | ExpertSlot::SharedUp => Some(rows.up),
        ExpertSlot::Down | ExpertSlot::SharedDown => None,
    }
}

/// Push the expert projections of `layer` ([`moe_projection_names`], issue
/// #3585), each as its raw parts when the bank stays packed
/// ([`Config::packed_expert_spec`]), else as one f32 tensor in the checkpoint's
/// `[out, in]` layout. A fused gate/up tensor is read as the slot's row band.
fn push_experts(out: &mut Vec<WeightSpec>, cfg: &Config, m: &MoeConfig, layer: usize) {
    for (slot, name) in moe_projection_names(cfg, layer) {
        let spec = cfg.packed_expert_spec(layer, slot);
        match (spec, fused_expert_rows(m, slot)) {
            // The reader refuses a packed fused bank, so this is f32.
            (_, Some(rows)) if !slot.is_shared() => out.push(WeightSpec::ExpertRows {
                name,
                start: rows.start,
                end: rows.end,
            }),
            (None, Some(rows)) => out.push(WeightSpec::StoredRows {
                name,
                start: rows.start,
                end: rows.end,
            }),
            (None, None) => out.push(WeightSpec::Whole(name)),
            (Some(spec), rows) => {
                for (part, name) in raw_parts(&name, packed_spec_biases(spec)) {
                    out.push(match &rows {
                        None => WeightSpec::QuantRaw { name, part },
                        Some(rows) => WeightSpec::QuantRawRows {
                            name,
                            part,
                            start: rows.start,
                            end: rows.end,
                        },
                    });
                }
                if spec.global_scale {
                    // Even when two slots share a fused matrix, the global
                    // belongs to the whole plane, not a row band.
                    let stem = name.strip_suffix(".weight").unwrap_or(&name);
                    out.push(WeightSpec::QuantRaw {
                        name: format!("{stem}.global_scale"),
                        part: QuantPart::GlobalScale,
                    });
                }
            }
        }
    }
}

fn phi4_base_projection(cfg: &Config, name: String) -> String {
    if cfg.phi4_lora.is_some() {
        name.strip_suffix(".weight")
            .map(|stem| format!("{stem}.base_layer.weight"))
            .unwrap_or(name)
    } else {
        name
    }
}

fn fused_gate_up(cfg: &Config, prefix: &str) -> (String, (usize, usize), (usize, usize)) {
    let s = crate::weight_names::scheme_names(cfg.weight_scheme);
    match cfg.weight_scheme {
        crate::emitter::WeightScheme::Molmo | crate::emitter::WeightScheme::Olmo => (
            format!("{prefix}{}", s.gate),
            (cfg.inter, 2 * cfg.inter),
            (0, cfg.inter),
        ),
        crate::emitter::WeightScheme::Molmo2 => (
            format!("{prefix}mlp.ff_proj.weight"),
            (cfg.inter, 2 * cfg.inter),
            (0, cfg.inter),
        ),
        _ => (
            format!("{prefix}mlp.gate_up_proj.weight"),
            (0, cfg.inter),
            (cfg.inter, 2 * cfg.inter),
        ),
    }
}

fn fused_qkv_name(cfg: &Config, prefix: &str) -> String {
    let s = crate::weight_names::scheme_names(cfg.weight_scheme);
    match cfg.weight_scheme {
        crate::emitter::WeightScheme::Molmo | crate::emitter::WeightScheme::Olmo => {
            format!("{prefix}{}", s.q_proj)
        }
        crate::emitter::WeightScheme::Molmo2 => format!("{prefix}self_attn.att_proj.weight"),
        crate::emitter::WeightScheme::Plamo2 => format!("{prefix}{}", s.q_proj),
        _ => format!("{prefix}self_attn.qkv_proj.weight"),
    }
}

/// Push one Phi4MM adapter's A/B pair. They are `Whole` specs, not `Proj`: the
/// emitter declares A as the checkpoint's `[rank, in]` and B as `[out, rank]` in
/// every projection layout and contracts them with the untransposed helpers, so
/// the loader must never apply the `InOut` transpose to them (issue #3362; a
/// `Proj` spec here broke single-sequence prefill with a `320x3072` vs
/// `3072x320` argument mismatch). `Whole` also keeps them f32-resident, which is
/// the element type the emitter declares.
fn push_phi4_lora_pair(out: &mut Vec<WeightSpec>, stem: &str, adapter: &str) {
    out.push(WeightSpec::Whole(format!("{stem}.lora_A.{adapter}.weight")));
    out.push(WeightSpec::Whole(format!("{stem}.lora_B.{adapter}.weight")));
}

/// One Mamba2 layer's tensors (issue #3338), in exactly the order
/// `take_ssm_layer_weights` (`emitter/model_recurrent.rs`) declares them: the
/// block norm, then the mixer's in_proj (+ bias), conv1d weight (+ bias),
/// dt_bias, A_log, D, gated-norm weight, and out_proj (+ bias). The two
/// projections go through [`push_proj`] like every other linear weight, so the
/// packed and f16-resident paths line up with `take_weight`.
/// One GatedDeltaNet layer's tensors (issue #3353), in exactly the order
/// `take_delta_mixer_weights` (`emitter/delta_model.rs`) declares them: the
/// delta input projections (fused `in_proj_qkvz` / `in_proj_ba` for Qwen3-Next,
/// separate `in_proj_qkv` / `in_proj_z` / `in_proj_b` / `in_proj_a` for
/// Qwen3.5), the short-conv weight, `dt_bias`, `A_log`, the gated norm weight,
/// and `out_proj`. The projections go through [`push_proj`] like every other
/// linear weight.
fn push_delta_layer_specs(out: &mut Vec<WeightSpec>, cfg: &Config, p: &str, quant: bool) {
    cfg.delta
        .as_ref()
        .expect("a GatedDelta mixer implies a DeltaConfig");
    let m = format!("{p}linear_attn.");
    if cfg.delta_fused_proj {
        push_proj(out, format!("{m}in_proj_qkvz.weight"), quant);
        push_proj(out, format!("{m}in_proj_ba.weight"), quant);
    } else {
        push_proj(out, format!("{m}in_proj_qkv.weight"), quant);
        push_proj(out, format!("{m}in_proj_z.weight"), quant);
        push_proj(out, format!("{m}in_proj_b.weight"), quant);
        push_proj(out, format!("{m}in_proj_a.weight"), quant);
    }
    // The conv weight is a `[conv_dim, 1, K]` depthwise kernel, uploaded as-is.
    out.push(WeightSpec::Whole(format!("{m}conv1d.weight")));
    for name in ["dt_bias", "A_log", "norm.weight"] {
        out.push(WeightSpec::Whole(format!("{m}{name}")));
    }
    push_proj(out, format!("{m}out_proj.weight"), quant);
}

fn push_ssm_layer_specs(out: &mut Vec<WeightSpec>, cfg: &Config, p: &str, quant: bool) {
    // A GatedDeltaNet layer (Qwen3-Next / Qwen3.5, issue #3353) has no block
    // `norm` here: its `input_layernorm` / `post_attention_layernorm` are pushed
    // by the general layer list, and only the mixer tensors belong to this path.
    if cfg.delta.is_some() {
        push_delta_layer_specs(out, cfg, p, quant);
        return;
    }
    // An LFM2 short-conv layer (issue #4200): `conv.in_proj`, the depthwise
    // `conv.conv` (uploaded as stored, either orientation), its optional bias,
    // and `conv.out_proj`. Its block norms and FFN belong to the general list.
    if let Some(sc) = cfg.short_conv.as_ref() {
        push_proj(out, format!("{p}conv.in_proj.weight"), quant);
        out.push(WeightSpec::Whole(format!("{p}conv.conv.weight")));
        if sc.bias {
            out.push(WeightSpec::Whole(format!("{p}conv.conv.bias")));
        }
        push_proj(out, format!("{p}conv.out_proj.weight"), quant);
        return;
    }
    let ssm = cfg
        .ssm
        .as_ref()
        .expect("a recurrent layer implies an SsmConfig");
    let m = if cfg.falcon_h1.is_some()
        || matches!(
            cfg.weight_scheme,
            crate::emitter::WeightScheme::Jamba | crate::emitter::WeightScheme::GraniteMoeHybrid
        ) {
        format!("{p}mamba.")
    } else if cfg.plamo2.is_some() {
        // The PLaMo 2 block norms are pushed with the layer's MLP norms.
        format!("{p}mixer.")
    } else {
        out.push(WeightSpec::Whole(format!("{p}norm.weight")));
        format!("{p}mixer.")
    };
    push_proj(out, format!("{m}in_proj.weight"), quant);
    if ssm.use_bias {
        out.push(WeightSpec::Whole(format!("{m}in_proj.bias")));
    }
    out.push(WeightSpec::Whole(format!("{m}conv1d.weight")));
    if ssm.use_conv_bias {
        out.push(WeightSpec::Whole(format!("{m}conv1d.bias")));
    }
    match ssm.kind {
        crate::emitter::SsmKind::Mamba2 => {
            for name in ["dt_bias", "A_log", "D"] {
                out.push(WeightSpec::Whole(format!("{m}{name}")));
            }
            if cfg.falcon_h1.as_ref().is_none_or(|f| f.rms_norm) {
                out.push(WeightSpec::Whole(format!("{m}norm.weight")));
            }
        }
        crate::emitter::SsmKind::Mamba1 { bcdt_norm, .. } => {
            push_proj(out, format!("{m}x_proj.weight"), quant);
            push_proj(out, format!("{m}dt_proj.weight"), quant);
            out.push(WeightSpec::Whole(format!("{m}dt_proj.bias")));
            for name in ["A_log", "D"] {
                out.push(WeightSpec::Whole(format!("{m}{name}")));
            }
            if bcdt_norm == crate::emitter::BcdtNorm::Weighted {
                for name in ["dt_layernorm", "b_layernorm", "c_layernorm"] {
                    out.push(WeightSpec::Whole(format!("{m}{name}.weight")));
                }
            }
        }
        crate::emitter::SsmKind::Plamo2 { .. } => {
            push_proj(out, format!("{m}bcdt_proj.weight"), quant);
            push_proj(out, format!("{m}dt_proj.weight"), quant);
            for name in [
                "dt_norm_weight",
                "B_norm_weight",
                "C_norm_weight",
                "A_log",
                "D",
                "dt_bias",
            ] {
                out.push(WeightSpec::Whole(format!("{m}{name}")));
            }
        }
    }
    push_proj(out, format!("{m}out_proj.weight"), quant);
    if cfg.falcon_h1.as_ref().map_or(ssm.use_bias, |f| f.out_bias) {
        out.push(WeightSpec::Whole(format!("{m}out_proj.bias")));
    }
}

/// One RWKV7 layer's tensors (issue #3355), in exactly the order
/// `rwkv7::take_layer_weights` (`emitter/model_rwkv7.rs`) declares them: the
/// two block norms (and layer 0's pre-norm), the six time-mix shift vectors,
/// the three per-head vectors, the four time-mix projections, the per-head
/// group-norm weight and bias, the four low-rank adapters, and the channel
/// mix's key / value / shift. The projections go through [`push_proj`] like
/// every other linear weight, so the f16-resident and packed paths line up
/// with the emitter's `take_weight`.
fn push_rwkv7_layer_specs(
    out: &mut Vec<WeightSpec>,
    cfg: &Config,
    p: &str,
    first: bool,
    quant: bool,
) {
    cfg.rwkv7
        .as_ref()
        .expect("an RWKV7 layer implies an Rwkv7Config");
    let a = format!("{p}attn.");
    let f = format!("{p}ffn.");
    out.push(WeightSpec::Whole(format!("{p}attn_norm.weight")));
    out.push(WeightSpec::Whole(format!("{p}ffn_norm.weight")));
    // Layer 0's pre-norm is applied once, before the first block.
    if first {
        out.push(WeightSpec::Whole(format!("{p}pre_norm.weight")));
    }
    for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
        out.push(WeightSpec::Whole(format!("{a}{name}")));
    }
    for name in ["k_k", "k_a", "r_k"] {
        out.push(WeightSpec::Whole(format!("{a}{name}")));
    }
    for name in ["r_proj", "k_proj", "v_proj", "o_proj"] {
        push_proj(out, format!("{a}{name}.weight"), quant);
    }
    out.push(WeightSpec::Whole(format!("{a}g_norm.weight")));
    out.push(WeightSpec::Whole(format!("{a}g_norm.bias")));
    for (lora, bias) in [("w_lora", true), ("a_lora", true), ("g_lora", false)] {
        push_proj(out, format!("{a}{lora}.lora.0.weight"), quant);
        push_proj(out, format!("{a}{lora}.lora.2.weight"), quant);
        if bias {
            out.push(WeightSpec::Whole(format!("{a}{lora}.lora.2.bias")));
        }
    }
    // Layer 0 has no value residual to mix, so the checkpoint has no `v_lora`
    // tensors there.
    if !first {
        push_proj(out, format!("{a}v_lora.lora.0.weight"), quant);
        push_proj(out, format!("{a}v_lora.lora.2.weight"), quant);
        out.push(WeightSpec::Whole(format!("{a}v_lora.lora.2.bias")));
    }
    push_proj(out, format!("{f}key.weight"), quant);
    push_proj(out, format!("{f}value.weight"), quant);
    out.push(WeightSpec::Whole(format!("{f}x_k")));
}

/// One RecurrentGemma RG-LRU mixer's tensors (issue #3356), in exactly the order
/// `take_rglru_mixer_weights` (`emitter/ssm_rglru.rs`) declares them. The block
/// norms and the MLP are pushed by the generic per-layer path; this list starts
/// at the mixer. The three projections go through [`push_proj`] like every other
/// linear weight.
fn push_rglru_layer_specs(out: &mut Vec<WeightSpec>, cfg: &Config, p: &str, quant: bool) {
    let _rg = cfg
        .rglru
        .as_ref()
        .expect("a RecurrentGemma layer implies an RgLruConfig");
    let m = format!("{p}temporal_block.");
    push_proj(out, format!("{m}linear_y.weight"), quant);
    out.push(WeightSpec::Whole(format!("{m}linear_y.bias")));
    push_proj(out, format!("{m}linear_x.weight"), quant);
    out.push(WeightSpec::Whole(format!("{m}linear_x.bias")));
    out.push(WeightSpec::Whole(format!("{m}conv_1d.weight")));
    out.push(WeightSpec::Whole(format!("{m}conv_1d.bias")));
    push_proj(out, format!("{m}linear_out.weight"), quant);
    out.push(WeightSpec::Whole(format!("{m}linear_out.bias")));
    let g = format!("{m}rg_lru.");
    out.push(WeightSpec::Whole(format!("{g}input_gate_weight")));
    out.push(WeightSpec::Whole(format!("{g}input_gate_bias")));
    out.push(WeightSpec::Whole(format!("{g}recurrent_gate_weight")));
    out.push(WeightSpec::Whole(format!("{g}recurrent_gate_bias")));
    out.push(WeightSpec::Whole(format!("{g}recurrent_param")));
}

/// One Kimi-Linear layer's tensor list, in exactly the order
/// `emitter::kimi::take_layer_weights` declares them (issue #3354): the dense
/// MLP when the layer is dense, the two block norms, then the KDA mixer or the
/// split per-head MLA projections, then the MLX-converted MoE bank.
///
/// The checkpoint is the MLX-converted layout: `A_log` / `dt_bias` are already
/// flattened, the short convs are `q_conv.conv.weight` / `k_conv` / `v_conv`,
/// the MLA layer ships `embed_q` / `unembed_out`, and the experts are stacked in
/// `mlp.switch_mlp.*` with the correction bias at `mlp.e_score_correction_bias`.
fn push_kimi_layer_specs_for(
    out: &mut Vec<WeightSpec>,
    cfg: &Config,
    p: &str,
    li: usize,
    quant: bool,
) {
    let s = crate::weight_names::scheme_names(cfg.weight_scheme);
    let delta = cfg
        .delta
        .as_ref()
        .expect("a Kimi-Linear layer implies a DeltaConfig");
    let moe_layer = cfg.is_moe_layer(li);
    if !moe_layer {
        push_proj(out, format!("{p}{}", s.down), quant);
        push_proj(out, format!("{p}{}", s.gate), quant);
    }
    out.push(WeightSpec::Whole(format!("{p}{}", s.input_layernorm)));
    out.push(WeightSpec::Whole(format!(
        "{p}{}",
        s.post_attention_layernorm
    )));
    if !moe_layer {
        push_proj(out, format!("{p}{}", s.up), quant);
    }
    let a = format!("{p}self_attn.");
    if cfg.layer_mixer(li) == crate::emitter::MixerKind::Kda {
        for name in ["q_proj", "k_proj", "v_proj"] {
            push_proj(out, format!("{a}{name}.weight"), quant);
        }
        for name in ["q_conv", "k_conv", "v_conv"] {
            out.push(WeightSpec::Whole(format!("{a}{name}.conv.weight")));
        }
        push_proj(out, format!("{a}f_a_proj.weight"), quant);
        push_proj(out, format!("{a}f_b_proj.weight"), quant);
        push_proj(out, format!("{a}b_proj.weight"), quant);
        push_proj(out, format!("{a}g_a_proj.weight"), quant);
        push_proj(out, format!("{a}g_b_proj.weight"), quant);
        for name in ["A_log", "dt_bias", "o_norm.weight"] {
            out.push(WeightSpec::Whole(format!("{a}{name}")));
        }
        push_proj(out, format!("{a}o_proj.weight"), quant);
        let _ = delta;
    } else {
        push_proj(out, format!("{a}q_proj.weight"), quant);
        push_proj(out, format!("{a}kv_a_proj_with_mqa.weight"), quant);
        for name in [
            "kv_a_layernorm.weight",
            "embed_q.weight",
            "unembed_out.weight",
        ] {
            out.push(WeightSpec::Whole(format!("{a}{name}")));
        }
        push_proj(out, format!("{a}o_proj.weight"), quant);
    }
    if moe_layer {
        let m = cfg.moe.as_ref().expect("a MoE layer has a MoeConfig");
        let mp = format!("{p}mlp.");
        out.push(WeightSpec::Whole(format!("{mp}gate.weight")));
        out.push(WeightSpec::Whole(format!("{mp}e_score_correction_bias")));
        push_experts(out, cfg, m, li);
    }
}

/// One standard-decoder MLA attention's tensor list (issue #4197), in exactly
/// the order `emitter::model::take_layer_weights` declares it: the q LoRA
/// triple (`q_a_proj`, `q_a_layernorm`, `q_b_proj`) or the direct `q_proj`,
/// the latent projection and its norm, the fused `kv_b_proj` or the split
/// `embed_q` / `unembed_out` pair, then `o_proj`. The split pair is loaded
/// whole in the checkpoint's per-head layout, as Kimi-Linear's is.
fn push_mla_attention_specs(
    out: &mut Vec<WeightSpec>,
    m: &crate::emitter::MlaConfig,
    a: &str,
    quant: bool,
) {
    if m.q_lora_rank.is_some() {
        push_proj(out, format!("{a}q_a_proj.weight"), quant);
        out.push(WeightSpec::Whole(format!("{a}q_a_layernorm.weight")));
        push_proj(out, format!("{a}q_b_proj.weight"), quant);
    } else {
        push_proj(out, format!("{a}q_proj.weight"), quant);
    }
    push_proj(out, format!("{a}kv_a_proj_with_mqa.weight"), quant);
    out.push(WeightSpec::Whole(format!("{a}kv_a_layernorm.weight")));
    match m.kv_layout {
        mlxcel_model_spec::mla::KvLayout::Fused => {
            push_proj(
                out,
                format!("{a}{}", mlxcel_model_spec::mla::KV_B_PROJ),
                quant,
            );
        }
        mlxcel_model_spec::mla::KvLayout::Split => {
            out.push(WeightSpec::Whole(format!(
                "{a}{}",
                mlxcel_model_spec::mla::EMBED_Q
            )));
            out.push(WeightSpec::Whole(format!(
                "{a}{}",
                mlxcel_model_spec::mla::UNEMBED_OUT
            )));
        }
    }
    push_proj(out, format!("{a}o_proj.weight"), quant);
}

/// [`weight_specs`] with the packed-path decision passed explicitly (so it is
/// testable without the `MLXCEL_XLA_QUANT` env). `quant` already folds in
/// [`Config::supports_packed_quant`], so it is `true` only for the standard Llama
/// layout; the fused / dense / MoE branches below are therefore never quantized
/// by it. The MoE expert bank has its own gate, [`Config::packed_expert_bank`]
/// (issue #3585), which the emitter's `take_moe_weights` reads too.
pub(crate) fn weight_specs_q(cfg: &Config, quant: bool) -> Vec<WeightSpec> {
    let s = crate::weight_names::scheme_names(cfg.weight_scheme);
    let hd = cfg.head_dim;
    let nq = cfg.n_q * hd;
    let nkv = cfg.n_kv * hd;
    let gated = !cfg.dense_mlp;

    let mut out: Vec<WeightSpec> = Vec::new();
    out.push(WeightSpec::Whole(s.embed.to_string()));
    // A non-parametric LayerNorm (OLMo, #4194) has no norm tensors: the emitter
    // takes no norm argument (`take_norm_weight`), so none is read here either.
    let norm_tensors = !cfg.norm_weightless;
    if norm_tensors {
        out.push(WeightSpec::Whole(s.final_norm.to_string()));
    }
    // #498 final-norm affine bias (LayerNorm archs only; Llama scheme).
    if cfg.norm_bias {
        out.push(WeightSpec::Whole("model.norm.bias".to_string()));
    }
    // The final logits operand, in the layout the graph declares (issue #2863).
    // `OutIn` keeps the checkpoint's `[V, H]` head (the untied `lm_head`, or the
    // tied `embed` for which no extra spec is pushed). `InOut` always uploads a
    // transposed `[H, V]` operand: the untied `lm_head`, or a second read of the
    // tied `embed` tensor after the gather's own `Whole` spec.
    match cfg.projection_layout {
        ProjectionLayout::OutIn => {
            if !cfg.tie_word_embeddings {
                out.push(WeightSpec::Whole(s.lm_head.to_string()));
            }
        }
        ProjectionLayout::InOut => {
            let name = if cfg.tie_word_embeddings {
                s.embed.to_string()
            } else {
                s.lm_head.to_string()
            };
            // issue #2891: when the checkpoint stores the head 4-bit, the decode
            // graph declares three raw packed parts (in the checkpoint's `[V, H]`
            // layout) and dispatches the native GEMV. Prefill keeps a
            // loader-dequantized transposed `[H, V]` operand instead of
            // reconstructing the whole matrix in the graph, so both are in the
            // shared list and every graph kind gets the same argument positions.
            if cfg.native_head {
                push_proj(&mut out, name.clone(), true);
                out.push(WeightSpec::Proj(name));
            } else {
                out.push(WeightSpec::Proj(name));
            }
        }
    }
    // Model-level per-layer input embedding tensors (Gemma 4 E2B / E4B,
    // #4234), after the head and before the layers, as `take_model_weights`
    // (`emitter/model_ple.rs`) declares them: the token table whole like
    // `embed` or as its raw affine triple (issue #4250), the projection as a
    // projection, its norm whole.
    if cfg.per_layer_input.is_some() {
        let root = s.layer_stem.strip_suffix("layers.").unwrap_or("");
        let table = format!("{root}embed_tokens_per_layer.weight");
        if cfg.packed_ple_table().is_some() {
            push_proj(&mut out, table, true);
        } else {
            out.push(WeightSpec::Whole(table));
        }
        push_proj(
            &mut out,
            format!("{root}per_layer_model_projection.weight"),
            quant,
        );
        out.push(WeightSpec::Whole(format!(
            "{root}per_layer_projection_norm.weight"
        )));
    }
    for i in 0..cfg.n_layers {
        let p = format!("{}{i}.", s.layer_stem);
        // An RWKV7 block has its own tensor list (issue #3355).
        if cfg.layer_mixer(i) == MixerKind::Rwkv7 {
            push_rwkv7_layer_specs(&mut out, cfg, &p, i == 0, quant);
            continue;
        }
        // A recurrent (Mamba2) layer has its own tensor list (issue #3338).
        if cfg.is_ffn_free_ssm_layer(i) {
            push_ssm_layer_specs(&mut out, cfg, &p, quant);
            continue;
        }
        // Kimi-Linear's KDA / MLA blocks take their own mixed list (issue #3354).
        if cfg.weight_scheme == crate::emitter::WeightScheme::KimiLinear {
            push_kimi_layer_specs_for(&mut out, cfg, &p, i, quant);
            continue;
        }
        let has_ffn = cfg.layer_has_ffn(i);
        let has_attn = cfg.layer_mixer(i).has_attention();
        let has_post = cfg.layer_has_post_mixer_norm(i);
        let owns_kv = cfg.kv_source(i).is_none();
        let nemotron = cfg.weight_scheme == crate::emitter::WeightScheme::NemotronH;
        // A MoE layer (issue #500) takes no dense MLP weights (down/gate/up); its
        // expert bank is appended after the attention weights / norms instead.
        let moe_layer = cfg.is_moe_layer(i);
        // A parallel MoE layer (Gemma 4 26B-A4B, #4233) keeps its dense MLP.
        let dense_mlp = cfg.layer_has_dense_mlp(i);
        // down (dense StarCoder2 uses c_proj; else the scheme's down projection).
        if dense_mlp {
            let name = if cfg.dense_mlp && !nemotron {
                format!("{p}mlp.c_proj.weight")
            } else {
                format!("{p}{}", s.down)
            };
            push_proj(&mut out, phi4_base_projection(cfg, name), quant);
        }
        // gate (gated MLP only; the first half of gate_up_proj for a fused Phi3).
        if dense_mlp && gated {
            if cfg.fused_gate_up {
                let (name, (start, end), _) = fused_gate_up(cfg, &p);
                out.push(WeightSpec::Rows {
                    name: phi4_base_projection(cfg, name),
                    start,
                    end,
                });
            } else {
                push_proj(
                    &mut out,
                    phi4_base_projection(cfg, format!("{p}{}", s.gate)),
                    quant,
                );
            }
        }
        // input_layernorm: present unless the OLMo reordered post-norm drops it.
        if cfg.has_input_norm() && norm_tensors {
            out.push(WeightSpec::Whole(format!("{p}{}", s.input_layernorm)));
        }
        // post_attention_layernorm: dropped for a parallel-block arch (Cohere).
        if has_post && norm_tensors {
            out.push(WeightSpec::Whole(format!(
                "{p}{}",
                s.post_attention_layernorm
            )));
        }
        // up (c_fc for dense; the second half of gate_up_proj for a fused Phi3).
        // Skipped on a MoE layer (issue #500), which has no dense up projection.
        if dense_mlp {
            if cfg.fused_gate_up {
                let (name, _, (start, end)) = fused_gate_up(cfg, &p);
                out.push(WeightSpec::Rows {
                    name: phi4_base_projection(cfg, name),
                    start,
                    end,
                });
            } else if cfg.dense_mlp && !nemotron {
                // `c_fc` is a projection like `c_proj`: the emitter takes it
                // through `take_weight`, so the loader must follow the graph's
                // layout and f16-resident rule for it (issue #2859; a `Whole`
                // spec here broke the single-sequence StarCoder2 engine).
                push_proj(&mut out, format!("{p}mlp.c_fc.weight"), quant);
            } else {
                push_proj(
                    &mut out,
                    phi4_base_projection(cfg, format!("{p}{}", s.up)),
                    quant,
                );
            }
        }
        // Attention projections. Youtu-VL uses the checkpoint's native MLA
        // factors; ordinary families keep wk/wo/wq/wv in their historical order.
        if !has_attn {
            // FFN-only block: no attention projections.
        } else if let Some(m) = cfg.mla {
            push_mla_attention_specs(&mut out, &m, &format!("{p}self_attn."), quant);
        } else if cfg.fused_qkv {
            let qkv = phi4_base_projection(cfg, fused_qkv_name(cfg, &p));
            out.push(WeightSpec::Rows {
                name: qkv.clone(),
                start: nq,
                end: nq + nkv,
            }); // wk
            out.push(WeightSpec::Proj(phi4_base_projection(
                cfg,
                format!("{p}{}", s.o_proj),
            ))); // wo
            out.push(WeightSpec::Rows {
                name: qkv.clone(),
                start: 0,
                end: nq,
            }); // wq
            out.push(WeightSpec::Rows {
                name: qkv,
                start: nq + nkv,
                end: nq + 2 * nkv,
            }); // wv
        } else {
            // A KV-shared layer (#4234) reads its donor's K/V: no `k_proj`,
            // `v_proj`, `k_norm` or k/v bias, as `take_layer_weights` declares.
            if owns_kv {
                push_proj(
                    &mut out,
                    phi4_base_projection(cfg, format!("{p}{}", s.k_proj)),
                    quant,
                );
            }
            push_proj(
                &mut out,
                phi4_base_projection(cfg, format!("{p}{}", s.o_proj)),
                quant,
            );
            push_proj(
                &mut out,
                phi4_base_projection(cfg, format!("{p}{}", s.q_proj)),
                quant,
            );
            // A K=V layer (Gemma 4 full attention, #4199) has no `v_proj`:
            // the emitter takes none (`take_layer_weights`).
            if owns_kv && !cfg.layer_attn(i).k_eq_v {
                push_proj(
                    &mut out,
                    phi4_base_projection(cfg, format!("{p}{}", s.v_proj)),
                    quant,
                );
            }
        }
        // q/k/v projection biases (k, q, v order).
        if has_attn && cfg.qkv_bias {
            if cfg.fused_qkv && cfg.weight_scheme == crate::emitter::WeightScheme::Molmo {
                let bias = format!("{p}{}", s.q_bias);
                out.push(WeightSpec::Elements {
                    name: bias.clone(),
                    start: nq,
                    end: nq + nkv,
                });
                out.push(WeightSpec::Elements {
                    name: bias.clone(),
                    start: 0,
                    end: nq,
                });
                out.push(WeightSpec::Elements {
                    name: bias,
                    start: nq + nkv,
                    end: nq + 2 * nkv,
                });
            } else {
                if owns_kv {
                    out.push(WeightSpec::Whole(format!("{p}{}", s.k_bias)));
                }
                out.push(WeightSpec::Whole(format!("{p}{}", s.q_bias)));
                if owns_kv {
                    out.push(WeightSpec::Whole(format!("{p}{}", s.v_bias)));
                }
            }
        }
        // q/k norms (Qwen3 / Gemma3 per-head, OLMo2/3 flat), q then k. Only an
        // attention layer has them (a PLaMo 2 Mamba block has none).
        // Llama 4's L2 norm has no weight (#4201).
        if cfg.has_qk_norm_weights() && has_attn {
            out.push(WeightSpec::Whole(format!("{p}{}", s.q_norm)));
            if owns_kv {
                out.push(WeightSpec::Whole(format!("{p}{}", s.k_norm)));
            }
        }
        // Feed-forward norms: Gemma2/3 add pre AND post; OLMo2/3 add post only.
        if cfg.has_pre_ff_norm() && norm_tensors {
            out.push(WeightSpec::Whole(format!("{p}{}", s.pre_ff_norm)));
        }
        if cfg.has_post_ff_norm() && norm_tensors {
            out.push(WeightSpec::Whole(format!("{p}{}", s.post_ff_norm)));
        }
        // #498 LayerNorm biases, the o_proj bias, and the MLP biases (Llama scheme).
        if cfg.norm_bias {
            out.push(WeightSpec::Whole(format!("{p}input_layernorm.bias")));
            if has_post {
                out.push(WeightSpec::Whole(format!(
                    "{p}post_attention_layernorm.bias"
                )));
            }
        }
        if has_attn && cfg.attn_o_bias {
            let name = if cfg.rglru.is_some() {
                // RecurrentGemma's o_proj lives under `temporal_block`.
                format!("{p}{}", s.o_proj.replace(".weight", ".bias"))
            } else {
                let stem = if nemotron { "mixer" } else { "self_attn" };
                format!("{p}{stem}.o_proj.bias")
            };
            out.push(WeightSpec::Whole(name));
        }
        // gpt-oss per-head attention sinks (issue #4198), after the o_proj bias
        // as `take_layer_weights` declares them.
        if has_attn && cfg.attn_sinks {
            out.push(WeightSpec::Whole(format!(
                "{p}{}",
                mlxcel_model_spec::gpt_oss::SINKS
            )));
        }
        if has_ffn && cfg.mlp_bias {
            if cfg.rglru.is_some() {
                // RecurrentGemma's MLP lives under `mlp_block`.
                out.push(WeightSpec::Whole(format!("{p}mlp_block.down_proj.bias")));
                out.push(WeightSpec::Whole(format!("{p}mlp_block.gate_proj.bias")));
                out.push(WeightSpec::Whole(format!("{p}mlp_block.up_proj.bias")));
            } else {
                out.push(WeightSpec::Whole(if cfg.dense_mlp && !nemotron {
                    format!("{p}mlp.c_proj.bias")
                } else {
                    format!(
                        "{p}{}.down_proj.bias",
                        if nemotron {
                            "mixer"
                        } else if cfg.falcon_h1.is_some() {
                            "feed_forward"
                        } else {
                            "mlp"
                        }
                    )
                }));
                if gated {
                    out.push(WeightSpec::Whole(format!(
                        "{p}{}.gate_proj.bias",
                        if cfg.falcon_h1.is_some() {
                            "feed_forward"
                        } else {
                            "mlp"
                        }
                    )));
                }
                out.push(WeightSpec::Whole(if cfg.dense_mlp && !nemotron {
                    format!("{p}mlp.c_fc.bias")
                } else {
                    format!(
                        "{p}{}.up_proj.bias",
                        if nemotron {
                            "mixer"
                        } else if cfg.falcon_h1.is_some() {
                            "feed_forward"
                        } else {
                            "mlp"
                        }
                    )
                }));
            }
        }
        // The Gemma 4 `[1]` layer scalar (#4199), after the biases.
        if cfg.layer_scalar {
            out.push(WeightSpec::Whole(format!("{p}layer_scalar")));
        }
        // The per-layer input embedding gate (#4234), after the layer scalar.
        if cfg.per_layer_input.is_some() {
            push_proj(&mut out, format!("{p}per_layer_input_gate.weight"), quant);
            push_proj(&mut out, format!("{p}per_layer_projection.weight"), quant);
            out.push(WeightSpec::Whole(format!(
                "{p}post_per_layer_input_norm.weight"
            )));
        }
        // MoE expert bank (issue #500), last in the layer: the router, the stacked
        // mlx-lm `switch_mlp` gate/up/down, then the optional shared expert (and its
        // sigmoid gate). `weight_prefix` is `mlp` (Qwen2-MoE) or `block_sparse_moe`
        // (Mixtral); the order mirrors `take_moe_weights` in `emitter/model.rs` and
        // the emitted args, so the loaded buffers line up with the graph.
        if moe_layer {
            let m = cfg.moe.as_ref().expect("a MoE layer has a MoeConfig");
            let mp = crate::weight_names::moe_tensor_prefix(&p, m.weight_prefix);
            let names = m.names;
            let router = names
                .router
                .unwrap_or_else(|| crate::weight_names::moe_router_stem(cfg.weight_scheme));
            out.push(WeightSpec::Whole(format!("{mp}{router}.weight")));
            // Gemma 4's router scales (#4233), as `take_moe_weights` takes them.
            if let MoeScoring::TopKSoftmax {
                scaled_input,
                per_expert_scale,
            } = m.scoring
            {
                if scaled_input {
                    out.push(WeightSpec::Whole(format!(
                        "{mp}{}",
                        names.router_input_scale
                    )));
                }
                if per_expert_scale {
                    out.push(WeightSpec::Whole(format!("{mp}{}", names.per_expert_scale)));
                }
            }
            if matches!(
                m.scoring,
                MoeScoring::Sigmoid {
                    correction_bias: true,
                    ..
                } | MoeScoring::SoftmaxCorrected
            ) {
                out.push(WeightSpec::Whole(format!("{mp}{}", names.correction_bias)));
            }
            push_experts(&mut out, cfg, m, i);
            if m.shared.is_some_and(|shared| shared.gated) {
                out.push(WeightSpec::Whole(format!("{mp}shared_expert_gate.weight")));
            }
            // gpt-oss router and stacked expert biases (issue #4198), last,
            // as `take_moe_weights` declares them.
            if m.expert_bias {
                let router = names
                    .router
                    .unwrap_or_else(|| crate::weight_names::moe_router_stem(cfg.weight_scheme));
                out.push(WeightSpec::Whole(format!("{mp}{router}.bias")));
                // `Config::from_json_str` refuses expert biases on any other bank.
                if let ExpertBank::Stacked(bank) = names.bank {
                    if m.expert_act.has_gate() {
                        out.push(WeightSpec::Whole(format!("{mp}{bank}.gate_proj.bias")));
                    }
                    out.push(WeightSpec::Whole(format!("{mp}{bank}.up_proj.bias")));
                    out.push(WeightSpec::Whole(format!("{mp}{bank}.down_proj.bias")));
                }
            }
            // A parallel block's three extra norms (Gemma 4, #4233), last.
            if m.parallel_dense {
                for norm in names.parallel_norms {
                    out.push(WeightSpec::Whole(format!("{p}{norm}.weight")));
                }
            }
        }
        if cfg.layer_mixer(i).is_recurrent() {
            if cfg.rglru.is_some() {
                push_rglru_layer_specs(&mut out, cfg, &p, quant);
            } else {
                push_ssm_layer_specs(&mut out, cfg, &p, quant);
            }
        }
        if cfg.phi4_lora.is_some() {
            for stem in [
                format!("{p}self_attn.qkv_proj"),
                format!("{p}self_attn.o_proj"),
                format!("{p}mlp.gate_up_proj"),
                format!("{p}mlp.down_proj"),
            ] {
                push_phi4_lora_pair(&mut out, &stem, "speech");
                push_phi4_lora_pair(&mut out, &stem, "vision");
            }
        }
    }
    out
}

/// Rows `[start, end)` of every expert of a row-major `[experts, rows, cols]`
/// bank, as a row-major `[experts, end - start, cols]` buffer (issue #4196).
pub(crate) fn slice_expert_rows(
    buf: &[f32],
    shape: &[usize],
    start: usize,
    end: usize,
) -> Result<Vec<f32>, String> {
    let [experts, rows, cols] = *shape else {
        return Err(format!(
            "an expert row slice needs a rank-3 [experts, rows, cols] bank, got {shape:?}"
        ));
    };
    if experts.checked_mul(rows).and_then(|n| n.checked_mul(cols)) != Some(buf.len()) {
        return Err(format!(
            "a {} element buffer is not the [{experts}, {rows}, {cols}] bank",
            buf.len()
        ));
    }
    if rows == 0 || cols == 0 {
        return Err(format!("an empty [{experts}, {rows}, {cols}] expert bank"));
    }
    if start > end || end > rows {
        return Err(format!(
            "expert row slice [{start}, {end}) out of range for {rows} rows"
        ));
    }
    let mut out = Vec::with_capacity(experts * (end - start) * cols);
    for expert in buf.chunks_exact(rows * cols) {
        out.extend_from_slice(&expert[start * cols..end * cols]);
    }
    Ok(out)
}

/// Slice rows `[start, end)` of a row-major `[out, in]` f32 buffer into a
/// `[end - start, in]` buffer (the Phi3 fused-projection split at load).
pub(crate) fn slice_rows(
    buf: &[f32],
    out: usize,
    start: usize,
    end: usize,
) -> Result<Vec<f32>, String> {
    if out == 0 || !buf.len().is_multiple_of(out) {
        return Err(format!(
            "cannot row-slice a {} element buffer as [{out}, in]",
            buf.len()
        ));
    }
    let in_ = buf.len() / out;
    if start > end || end > out {
        return Err(format!(
            "row slice [{start}, {end}) out of range for {out} rows"
        ));
    }
    Ok(buf[start * in_..end * in_].to_vec())
}

/// Transpose a row-major `[out, in]` f32 projection into the `[in, out]` layout
/// the graphs declare (issue #2859).
///
/// The checkpoint stores projections `[out, in]`; the graph contracts the
/// weight's input axis so IREE never materializes a transpose per decode step.
/// Done once at upload, in 32x32 blocks so each block fits a cache line span.
pub(crate) fn transpose_projection(buf: &[f32], out: usize, in_: usize) -> Vec<f32> {
    assert_eq!(
        buf.len(),
        out.saturating_mul(in_),
        "projection buffer is [out, in]"
    );
    const BLOCK: usize = 32;
    let mut t = vec![0.0f32; buf.len()];
    // Bands of whole `[in]` rows of the result, so each thread owns a disjoint
    // slice of `t` and reads `buf` only.
    fill_rows_parallel(
        &mut t,
        out,
        conversion_threads(buf.len()),
        |first_in, band| {
            let band_in = band.len() / out.max(1);
            for ob in (0..out).step_by(BLOCK) {
                let o_end = (ob + BLOCK).min(out);
                for ib in (0..band_in).step_by(BLOCK) {
                    let i_end = (ib + BLOCK).min(band_in);
                    for o in ob..o_end {
                        for i in ib..i_end {
                            band[i * out + o] = buf[o * in_ + first_in + i];
                        }
                    }
                }
            }
        },
    );
    t
}

/// Elements below which a load-time conversion stays on the calling thread: on
/// the norms, biases and other small tensors a thread costs more than it saves.
const PARALLEL_MIN_ELEMENTS: usize = 1 << 20;

/// Upper bound on load-time conversion threads (issue #2961). The conversions
/// are memory-bound, so they stop scaling well before a large core count.
const PARALLEL_MAX_THREADS: usize = 16;

/// Threads to convert a tensor of `elements` values with.
pub(crate) fn conversion_threads(elements: usize) -> usize {
    if elements < PARALLEL_MIN_ELEMENTS {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(PARALLEL_MAX_THREADS)
}

/// Fill `out` in bands of whole `row_len`-element rows, one scoped thread per
/// band (issue #2961).
///
/// `fill(first_row, band)` receives the index of the band's first row and must
/// compute every element from its position alone. Each element is then written
/// by exactly one thread with the same arithmetic as the serial loop, so the
/// result is bit-identical for every thread count.
pub(crate) fn fill_rows_parallel<T: Send>(
    out: &mut [T],
    row_len: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    let rows = out.len().checked_div(row_len).unwrap_or(0);
    if threads <= 1 || rows <= 1 {
        fill(0, out);
        return;
    }
    let band_rows = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (band, chunk) in out.chunks_mut(band_rows * row_len).enumerate() {
            let fill = &fill;
            scope.spawn(move || fill(band * band_rows, chunk));
        }
    });
}

/// bf16 little-endian bytes -> f32 (bf16 is the high 16 bits of f32).
pub(crate) fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

pub(crate) use crate::float::{f32_to_f16_bits, half_to_f32, round_bf16_f32};

/// f16 little-endian bytes -> f32, via a 65536-entry `u16 -> f32` lookup table.
/// The table is built once (every f16 bit pattern, exact) and then each element
/// is a single index, so widening a multi-GB checkpoint is memory-bound rather
/// than arithmetic-bound (an 8B-param checkpoint otherwise spends minutes in
/// per-element `powi`).
pub(crate) fn f16_to_f32(bytes: &[u8]) -> Vec<f32> {
    // Built once per process rather than once per call: a quantized checkpoint
    // widens two f16 buffers (scales, biases) per projection (issue #2961).
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| (0..=u16::MAX).map(half_to_f32).collect());
    bytes
        .chunks_exact(2)
        .map(|c| table[u16::from_le_bytes([c[0], c[1]]) as usize])
        .collect()
}

/// f32 little-endian bytes -> f32 (a plain reinterpret, for f32 checkpoints).
pub(crate) fn f32_le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Pack a row-major f32 weight to its little-endian f16 bit pattern for an
/// f16-resident device upload (issue #572), via [`f32_to_f16_bits`] (RNE, matching
/// the in-graph demotion). The `u16` values are native-endian; the shim copies the
/// raw bytes, so on a little-endian host they land as the f16 buffer IREE expects.
pub(crate) fn pack_f16(data: &[f32]) -> Vec<u16> {
    let mut packed = vec![0u16; data.len()];
    fill_rows_parallel(
        &mut packed,
        1,
        conversion_threads(data.len()),
        |first, band| {
            let source = &data[first..first + band.len()];
            for (dst, &x) in band.iter_mut().zip(source) {
                *dst = f32_to_f16_bits(x);
            }
        },
    );
    packed
}

/// Dequantize one MLX affine-quantized weight to row-major `[out, in]` f32.
///
/// `packed` is the row-major `[out, in_packed]` u32 weight (little-endian bytes,
/// `in_packed = in * bits / 32`); `scales` / `biases` are the row-major
/// `[out, in/group_size]` f16 buffers. Each weight is recovered as
/// `w[o,i] = q[o,i] * scale[o, i/group_size] + bias[o, i/group_size]`, where `q`
/// is the `bits`-wide value unpacked low-order-first from `packed[o, i/(32/bits)]`
/// (the MLX affine layout). The graph runs in f32, so the packed weights are
/// widened here once at load.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
    scales_bf16: bool,
) -> Result<Vec<f32>, String> {
    dequantize_affine_with_metadata(
        packed,
        scales,
        biases,
        out,
        in_packed,
        bits,
        group_size,
        if scales_bf16 {
            AffineMetadataDType::BFloat16
        } else {
            AffineMetadataDType::Float16
        },
    )
}

/// Molmo2's converted 8-bit checkpoint keeps affine scales and biases as F32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine_f32(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    dequantize_affine_with_metadata(
        packed,
        scales,
        biases,
        out,
        in_packed,
        bits,
        group_size,
        AffineMetadataDType::Float32,
    )
}

#[derive(Clone, Copy)]
enum AffineMetadataDType {
    Float16,
    BFloat16,
    Float32,
}

/// Affine widths the load-time decoder handles: the MLX widths an mlx-lm
/// mixed-bit export can carry (issue #4193). 1-bit layouts run on mlxcel's
/// own kernels and are not decoded here.
pub(crate) const DEQUANT_AFFINE_BITS: [usize; 6] = [2, 3, 4, 5, 6, 8];

/// The unpacked input width of an affine row of `in_packed` u32 words.
pub(crate) fn affine_in_dim(in_packed: usize, bits: usize) -> Result<usize, String> {
    if !DEQUANT_AFFINE_BITS.contains(&bits) {
        return Err(format!(
            "unsupported quantization bits {bits} (expected one of {DEQUANT_AFFINE_BITS:?})"
        ));
    }
    let total = in_packed
        .checked_mul(32)
        .ok_or_else(|| format!("packed width {in_packed} overflows"))?;
    if !total.is_multiple_of(bits) {
        return Err(format!(
            "{in_packed} packed words do not hold a whole number of {bits}-bit values"
        ));
    }
    Ok(total / bits)
}

#[allow(clippy::too_many_arguments)]
fn dequantize_affine_with_metadata(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
    metadata_dtype: AffineMetadataDType,
) -> Result<Vec<f32>, String> {
    let in_ = affine_in_dim(in_packed, bits)?;
    if group_size == 0 || !in_.is_multiple_of(group_size) {
        return Err(format!(
            "quantization group_size {group_size} does not divide in dimension {in_}"
        ));
    }
    let n_groups = in_ / group_size;
    if packed.len() != out * in_packed * 4 {
        return Err(format!(
            "packed weight is {} bytes, expected {} ([{out}, {in_packed}] u32)",
            packed.len(),
            out * in_packed * 4
        ));
    }
    let (scales, biases) = match metadata_dtype {
        AffineMetadataDType::Float16 => (f16_to_f32(scales), f16_to_f32(biases)),
        AffineMetadataDType::BFloat16 => (bf16_to_f32(scales), bf16_to_f32(biases)),
        AffineMetadataDType::Float32 => (f32_le_to_f32(scales), f32_le_to_f32(biases)),
    };
    if scales.len() != out * n_groups || biases.len() != out * n_groups {
        return Err(format!(
            "scales/biases have {}/{} elements, expected {} ([{out}, {n_groups}])",
            scales.len(),
            biases.len(),
            out * n_groups
        ));
    }
    let mask: u32 = (1u32 << bits) - 1;
    let mut w = vec![0f32; out * in_];
    if !32usize.is_multiple_of(bits) {
        // 3-, 5- and 6-bit values straddle the u32 words: MLX packs them as
        // one little-endian bit stream per row, value `i` at bits
        // `[i * bits, (i + 1) * bits)` (`affine_dequantize` in
        // `mlx/backend/metal/kernels/quantized.h`; issue #4193).
        fill_rows_parallel(
            &mut w,
            in_,
            conversion_threads(out * in_),
            |first_row, band| {
                for (r, wrow) in band.chunks_exact_mut(in_).enumerate() {
                    let o = first_row + r;
                    let row = &packed[o * in_packed * 4..(o + 1) * in_packed * 4];
                    let grow = o * n_groups;
                    for (i, value) in wrow.iter_mut().enumerate() {
                        let bit = i * bits;
                        let byte = bit / 8;
                        let mut window = u32::from(row[byte]);
                        if byte + 1 < row.len() {
                            window |= u32::from(row[byte + 1]) << 8;
                        }
                        let q = ((window >> (bit % 8)) & mask) as f32;
                        let g = i / group_size;
                        *value = q * scales[grow + g] + biases[grow + g];
                    }
                }
            },
        );
        return Ok(w);
    }
    let per_u32 = 32 / bits; // values packed per u32
    // Rows are independent, so bands of rows convert on separate threads with
    // the serial loop's arithmetic (issue #2961).
    fill_rows_parallel(
        &mut w,
        in_,
        conversion_threads(out * in_),
        |first_row, band| {
            for (r, wrow) in band.chunks_exact_mut(in_).enumerate() {
                let o = first_row + r;
                let row = &packed[o * in_packed * 4..(o + 1) * in_packed * 4];
                let grow = o * n_groups;
                for p in 0..in_packed {
                    let u = u32::from_le_bytes([
                        row[p * 4],
                        row[p * 4 + 1],
                        row[p * 4 + 2],
                        row[p * 4 + 3],
                    ]);
                    for j in 0..per_u32 {
                        let i = p * per_u32 + j;
                        let q = ((u >> (bits * j)) & mask) as f32;
                        let g = i / group_size;
                        wrow[i] = q * scales[grow + g] + biases[grow + g];
                    }
                }
            }
        },
    );
    Ok(w)
}

/// Validated geometry and BF16 metadata shared by the MLX-matching BF16
/// carrier variants ([`dequantize_affine_bf16_sequential`] and
/// [`dequantize_affine_bf16_single_round`]).
struct AffineBf16Carrier {
    per_u32: usize,
    in_: usize,
    n_groups: usize,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn validate_affine_bf16_carrier(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<AffineBf16Carrier, String> {
    if !(bits == 4 || bits == 8) {
        return Err(format!(
            "unsupported quantization bits {bits} (expected 4 or 8)"
        ));
    }
    let per_u32 = 32 / bits;
    let in_ = in_packed * per_u32;
    if group_size == 0 || !in_.is_multiple_of(group_size) {
        return Err(format!(
            "quantization group_size {group_size} does not divide in dimension {in_}"
        ));
    }
    let n_groups = in_ / group_size;
    if packed.len() != out * in_packed * 4 {
        return Err(format!(
            "packed weight is {} bytes, expected {} ([{out}, {in_packed}] u32)",
            packed.len(),
            out * in_packed * 4
        ));
    }
    let scales = bf16_to_f32(scales);
    let biases = bf16_to_f32(biases);
    if scales.len() != out * n_groups || biases.len() != out * n_groups {
        return Err(format!(
            "scales/biases have {}/{} elements, expected {} ([{out}, {n_groups}])",
            scales.len(),
            biases.len(),
            out * n_groups
        ));
    }
    Ok(AffineBf16Carrier {
        per_u32,
        in_,
        n_groups,
        scales,
        biases,
    })
}

/// Match MLX CPU's affine dequantization for BF16 scales and biases.
///
/// The CPU kernel materializes `q * scale` as BF16 before adding the BF16
/// zero point, so both operations round independently:
/// `bf16(bf16(q * scale) + bias)`. Preserve those values in f32 carriers for
/// the public IREE graph ABI. MLX's GPU kernel rounds once instead; use
/// [`dequantize_affine_bf16_single_round`] to match a GPU-executed
/// `mx.dequantize`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine_bf16_sequential(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    let AffineBf16Carrier {
        per_u32,
        in_,
        n_groups,
        scales,
        biases,
    } = validate_affine_bf16_carrier(packed, scales, biases, out, in_packed, bits, group_size)?;
    let mask = (1u32 << bits) - 1;
    let mut weights = vec![0.0; out * in_];
    if bits == 4 {
        // Reuse one LUT bank across all output rows. The embedding table has
        // hundreds of thousands of rows, so allocating it inside this loop
        // would erase most of the dequantization speedup.
        let mut luts = vec![[0.0f32; 16]; n_groups];
        for output in 0..out {
            let row = &packed[output * in_packed * 4..(output + 1) * in_packed * 4];
            let group_row = output * n_groups;
            let weight_row = output * in_;
            // A Gemma3n E2B group has 64 lanes but only 16 possible nibble
            // values. Compute the sequentially-rounded BF16 affine result once
            // per value and group, then decode the packed row through the tiny
            // hot LUT.
            for (group_index, lut) in luts.iter_mut().enumerate() {
                let group = group_row + group_index;
                for (quantized, value) in lut.iter_mut().enumerate() {
                    let scaled = round_bf16_f32(quantized as f32 * scales[group]);
                    *value = round_bf16_f32(scaled + biases[group]);
                }
            }
            for packed_index in 0..in_packed {
                let offset = packed_index * 4;
                let word = u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                for lane in 0..per_u32 {
                    let input = packed_index * per_u32 + lane;
                    let quantized = ((word >> (bits * lane)) & mask) as usize;
                    weights[weight_row + input] = luts[input / group_size][quantized];
                }
            }
        }
    } else {
        // A 256-entry table can cost more than the usual 8-bit group saves, so
        // retain the direct sequential-round calculation for uncommon 8-bit
        // checkpoints.
        for output in 0..out {
            let row = &packed[output * in_packed * 4..(output + 1) * in_packed * 4];
            let group_row = output * n_groups;
            let weight_row = output * in_;
            for packed_index in 0..in_packed {
                let offset = packed_index * 4;
                let word = u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                for lane in 0..per_u32 {
                    let input = packed_index * per_u32 + lane;
                    let quantized = ((word >> (bits * lane)) & mask) as f32;
                    let group = group_row + input / group_size;
                    let scaled = round_bf16_f32(quantized * scales[group]);
                    weights[weight_row + input] = round_bf16_f32(scaled + biases[group]);
                }
            }
        }
    }
    Ok(weights)
}

/// Match MLX GPU's affine dequantization for BF16 scales and biases.
///
/// MLX's GPU `mx.dequantize` kernel computes `q * scale + bias` in f32 and
/// rounds the result once to BF16, while the CPU kernel materializes
/// `bf16(q * scale)` before adding the BF16 zero point (see
/// [`dequantize_affine_bf16_sequential`]). Verified bit-exact against
/// `mx.dequantize` on CUDA for the pinned Gemma3n E2B checkpoint
/// (4194304/4194304 values) and synthetic wide-magnitude weights (262144/262144
/// values). A carrier built with the wrong variant fails a weight-carrier
/// comparison by construction: the two roundings disagree by one ulp on about
/// half of 4-bit values. Diagnostics-only: the production loaders use the
/// sequential variant, so this is gated to keep the non-diagnostics build free
/// of dead code.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine_bf16_single_round(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    let AffineBf16Carrier {
        per_u32,
        in_,
        n_groups,
        scales,
        biases,
    } = validate_affine_bf16_carrier(packed, scales, biases, out, in_packed, bits, group_size)?;
    let mask = (1u32 << bits) - 1;
    let mut weights = vec![0.0; out * in_];
    if bits == 4 {
        // Reuse one LUT bank across all output rows, as in the sequential
        // variant: the LUT entry depends only on the quantized value, the
        // group's scale and the group's bias.
        let mut luts = vec![[0.0f32; 16]; n_groups];
        for output in 0..out {
            let row = &packed[output * in_packed * 4..(output + 1) * in_packed * 4];
            let group_row = output * n_groups;
            let weight_row = output * in_;
            for (group_index, lut) in luts.iter_mut().enumerate() {
                let group = group_row + group_index;
                for (quantized, value) in lut.iter_mut().enumerate() {
                    *value = round_bf16_f32(quantized as f32 * scales[group] + biases[group]);
                }
            }
            for packed_index in 0..in_packed {
                let offset = packed_index * 4;
                let word = u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                for lane in 0..per_u32 {
                    let input = packed_index * per_u32 + lane;
                    let quantized = ((word >> (bits * lane)) & mask) as usize;
                    weights[weight_row + input] = luts[input / group_size][quantized];
                }
            }
        }
    } else {
        for output in 0..out {
            let row = &packed[output * in_packed * 4..(output + 1) * in_packed * 4];
            let group_row = output * n_groups;
            let weight_row = output * in_;
            for packed_index in 0..in_packed {
                let offset = packed_index * 4;
                let word = u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                for lane in 0..per_u32 {
                    let input = packed_index * per_u32 + lane;
                    let quantized = ((word >> (bits * lane)) & mask) as f32;
                    let group = group_row + input / group_size;
                    weights[weight_row + input] =
                        round_bf16_f32(quantized * scales[group] + biases[group]);
                }
            }
        }
    }
    Ok(weights)
}

/// Dequantize a STACKED mlx-lm affine-quantized expert weight (issue #500) to
/// row-major `[experts, out, in]` f32. The MoE `switch_mlp` projections pack all
/// `experts` into one `[experts, out, in_packed]` U32 tensor with companion
/// `[experts, out, in/group_size]` f16 `scales` / `biases`; this dequantizes each
/// expert's `[out, in_packed]` slab with [`dequantize_affine`] and concatenates
/// them, so the loader hands the emitter's `[E, out, in]` expert arg one f32
/// buffer. Byte-for-byte identical to dequantizing each expert separately.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine_stacked(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    experts: usize,
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
    scales_bf16: bool,
) -> Result<Vec<f32>, String> {
    dequantize_affine_stacked_with_metadata(
        packed,
        scales,
        biases,
        experts,
        out,
        in_packed,
        bits,
        group_size,
        if scales_bf16 {
            AffineMetadataDType::BFloat16
        } else {
            AffineMetadataDType::Float16
        },
    )
}

/// [`dequantize_affine_stacked`] for a bank whose scales and biases are F32,
/// as the LFM2-MoE MLX conversions store them (issue #4200).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_affine_stacked_f32(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    experts: usize,
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    dequantize_affine_stacked_with_metadata(
        packed,
        scales,
        biases,
        experts,
        out,
        in_packed,
        bits,
        group_size,
        AffineMetadataDType::Float32,
    )
}

#[allow(clippy::too_many_arguments)]
fn dequantize_affine_stacked_with_metadata(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    experts: usize,
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
    metadata: AffineMetadataDType,
) -> Result<Vec<f32>, String> {
    if experts == 0 {
        return Err("stacked expert weight has 0 experts".to_string());
    }
    let in_ = affine_in_dim(in_packed, bits)?;
    if group_size == 0 || !in_.is_multiple_of(group_size) {
        return Err(format!(
            "quantization group_size {group_size} does not divide in dimension {in_}"
        ));
    }
    let n_groups = in_ / group_size;
    // Per-expert strides: the U32 weight is 4 bytes/element, the scales/biases
    // 2 (f16 / bf16) or 4 (f32) bytes/element. The per-slab decode re-validates
    // each slab's exact sizes.
    let sb_bytes = match metadata {
        AffineMetadataDType::Float32 => 4,
        AffineMetadataDType::Float16 | AffineMetadataDType::BFloat16 => 2,
    };
    let packed_stride = out * in_packed * 4;
    let sb_stride = out * n_groups * sb_bytes;
    if packed.len() != experts * packed_stride {
        return Err(format!(
            "stacked packed weight is {} bytes, expected {} ([{experts}, {out}, {in_packed}] u32)",
            packed.len(),
            experts * packed_stride
        ));
    }
    if scales.len() != experts * sb_stride || biases.len() != experts * sb_stride {
        return Err(format!(
            "stacked scales/biases have {}/{} bytes, expected {} ([{experts}, {out}, {n_groups}] {}-bit)",
            scales.len(),
            biases.len(),
            experts * sb_stride,
            sb_bytes * 8
        ));
    }
    let mut w = Vec::with_capacity(experts * out * in_);
    for e in 0..experts {
        let p = &packed[e * packed_stride..(e + 1) * packed_stride];
        let s = &scales[e * sb_stride..(e + 1) * sb_stride];
        let bi = &biases[e * sb_stride..(e + 1) * sb_stride];
        let slab =
            dequantize_affine_with_metadata(p, s, bi, out, in_packed, bits, group_size, metadata)?;
        w.extend_from_slice(&slab);
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    /// 3- and 5-bit values also straddle the u32 words; one bit stream per row
    /// with 32 values fills exactly `bits` words.
    #[test]
    fn three_and_five_bit_affine_rows_decode_the_mlx_bit_stream() {
        for bits in [3usize, 5] {
            let modulus = 1u32 << bits;
            let values: Vec<u32> = (0..32).map(|i| (i * 5 + 1) % modulus).collect();
            let mut bytes = vec![0u8; bits * 4];
            for (i, &v) in values.iter().enumerate() {
                for b in 0..bits {
                    if (v >> b) & 1 == 1 {
                        let bit = i * bits + b;
                        bytes[bit / 8] |= 1 << (bit % 8);
                    }
                }
            }
            let f16 = |x: f32| f32_to_f16_bits(x).to_le_bytes();
            let scales: Vec<u8> = [0.5f32, 2.0].iter().flat_map(|&x| f16(x)).collect();
            let biases: Vec<u8> = [-1.0f32, 1.0].iter().flat_map(|&x| f16(x)).collect();
            let got =
                dequantize_affine(&bytes, &scales, &biases, 1, bits, bits, 16, false).unwrap();
            let want: Vec<f32> = values
                .iter()
                .enumerate()
                .map(|(i, &q)| {
                    if i < 16 {
                        q as f32 * 0.5 - 1.0
                    } else {
                        q as f32 * 2.0 + 1.0
                    }
                })
                .collect();
            assert_eq!(got, want, "{bits}-bit");
        }
    }

    /// 6-bit affine (dots.llm1 mixed 4/6-bit, issue #4193): MLX packs the
    /// values as one little-endian bit stream per row. Four values fill three
    /// bytes; the expected values are packed by hand here.
    #[test]
    fn six_bit_affine_rows_decode_the_mlx_bit_stream() {
        // Values 0..64 cycle; 32 values per row = 6 words.
        let values: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 64).collect();
        let mut bytes = vec![0u8; 24];
        for (i, &v) in values.iter().enumerate() {
            for b in 0..6 {
                if (v >> b) & 1 == 1 {
                    let bit = i * 6 + b;
                    bytes[bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        let f16 = |x: f32| f32_to_f16_bits(x).to_le_bytes();
        let scales: Vec<u8> = [0.5f32, 2.0].iter().flat_map(|&x| f16(x)).collect();
        let biases: Vec<u8> = [-1.0f32, 1.0].iter().flat_map(|&x| f16(x)).collect();
        let got = dequantize_affine(&bytes, &scales, &biases, 1, 6, 6, 16, false).unwrap();
        let want: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                if i < 16 {
                    q as f32 * 0.5 - 1.0
                } else {
                    q as f32 * 2.0 + 1.0
                }
            })
            .collect();
        assert_eq!(got, want);
        // The plan resolves dots.llm1's 6-bit `down_proj` header to 6 bits, and the
        // decoder takes that width.
        let plan = mlxcel_model_spec::quant::QuantPlan::from_config(&serde_json::json!({
            "quantization": {"bits": 4, "group_size": 64,
                "model.layers.0.mlp.down_proj": {"bits": 6, "group_size": 64}}
        }))
        .unwrap()
        .unwrap();
        let spec = plan
            .for_tensor(
                "model.layers.0.mlp.down_proj.weight",
                &[4096, 2052],
                &[4096, 171],
                "BF16",
                true,
            )
            .unwrap();
        assert_eq!(spec.bits, 6);
        assert_eq!(affine_in_dim(2052, spec.bits), Ok(10944));
        // A width the decoder does not take is still an error.
        assert!(affine_in_dim(4, 7).is_err());
    }

    use super::*;
    use crate::emitter::{Phi4LoraConfig, WeightScheme};

    #[test]
    fn molmo_v1_maps_fused_olmo_weights_without_decoder_duplication() {
        let config = Config::from_json_str(
            r#"{
                "model_type":"molmo",
                "hidden_size":8,
                "intermediate_size":24,
                "num_hidden_layers":1,
                "num_attention_heads":2,
                "num_key_value_heads":1,
                "layer_norm_eps":0.00001,
                "rope_theta":1000000.0,
                "vocab_size":32,
                "qkv_bias":true,
                "tie_word_embeddings":false,
                "quantization":{"bits":4,"group_size":4}
            }"#,
        )
        .unwrap();
        assert_eq!(config.weight_scheme, WeightScheme::Molmo);
        assert_eq!(config.inter, 12, "Molmo config stores fused gate+up width");
        assert!(config.fused_qkv && config.fused_gate_up);
        assert!(config.qkv_bias && !config.rope_interleaved);
        let interleaved = Config::from_json_str(
            r#"{
                "model_type":"molmo",
                "hidden_size":8,
                "intermediate_size":24,
                "num_hidden_layers":1,
                "num_attention_heads":2,
                "num_key_value_heads":1,
                "layer_norm_eps":0.00001,
                "rope_theta":1000000.0,
                "rope_impl":"interleave",
                "vocab_size":32,
                "qkv_bias":true,
                "tie_word_embeddings":false,
                "quantization":{"bits":4,"group_size":4}
            }"#,
        )
        .unwrap();
        assert!(interleaved.rope_interleaved);

        let specs = weight_specs_q(&config, false);
        assert_eq!(
            specs[0],
            WeightSpec::Whole("language_model.model.wte.embedding".to_string())
        );
        assert_eq!(
            specs[2],
            WeightSpec::Whole("language_model.model.ff_out.weight".to_string())
        );
        let rows = |start, end| WeightSpec::Rows {
            name: "language_model.model.blocks.0.att_proj.weight".to_string(),
            start,
            end,
        };
        assert!(specs.contains(&rows(8, 12)));
        assert!(specs.contains(&rows(0, 8)));
        assert!(specs.contains(&rows(12, 16)));
        let fused_mlp_slices = specs
            .iter()
            .filter(|spec| spec.tensor_name() == "language_model.model.blocks.0.ff_proj.weight")
            .collect::<Vec<_>>();
        assert_eq!(
            fused_mlp_slices,
            [
                &WeightSpec::Rows {
                    name: "language_model.model.blocks.0.ff_proj.weight".to_string(),
                    start: 12,
                    end: 24,
                },
                &WeightSpec::Rows {
                    name: "language_model.model.blocks.0.ff_proj.weight".to_string(),
                    start: 0,
                    end: 12,
                },
            ],
            "the shared emitter takes gate then value, while Molmo stores value then gate"
        );
        let value = 1.0f32;
        let gate = 4.0f32;
        let expected = gate / (1.0 + (-gate).exp()) * value;
        let reversed = value / (1.0 + (-value).exp()) * gate;
        assert_ne!(
            expected, reversed,
            "the fixture must detect applying SiLU to the wrong fused half"
        );
        assert!(specs.contains(&WeightSpec::Elements {
            name: "language_model.model.blocks.0.att_proj.bias".to_string(),
            start: 8,
            end: 12,
        }));
    }

    fn phi4_config() -> Config {
        Config {
            hidden: 8,
            inter: 16,
            n_layers: 2,
            n_q: 2,
            n_kv: 1,
            head_dim: 4,
            rotary_dim: Some(4),
            vocab: 32,
            tie_word_embeddings: true,
            fused_qkv: true,
            fused_gate_up: true,
            phi4_lora: Some(Phi4LoraConfig {
                speech_rank: 3,
                speech_scale: 2.0,
                vision_rank: 2,
                vision_scale: 2.5,
            }),
            ..Config::llama_3_2_1b()
        }
    }

    #[test]
    fn inout_head_spec_is_a_transposed_projection() {
        // Tied (llama-3.2-1b): the embed tensor is read twice, once as the
        // gather's whole tensor and once as the transposed head operand.
        let tied = Config::llama_3_2_1b();
        let out_in = weight_specs_q(&tied, false);
        assert_eq!(
            out_in[0],
            WeightSpec::Whole("model.embed_tokens.weight".to_string())
        );
        assert_eq!(
            out_in[1],
            WeightSpec::Whole("model.norm.weight".to_string())
        );
        assert!(
            !out_in.iter().any(
                |spec| matches!(spec, WeightSpec::Proj(name) if name == "model.embed_tokens.weight")
            ),
            "the tied OutIn head adds no projection spec"
        );

        let mut inout = tied.clone();
        inout.projection_layout = ProjectionLayout::InOut;
        let specs = weight_specs_q(&inout, false);
        assert_eq!(
            specs[0],
            WeightSpec::Whole("model.embed_tokens.weight".to_string())
        );
        assert_eq!(
            specs[2],
            WeightSpec::Proj("model.embed_tokens.weight".to_string()),
            "the InOut head follows the norm as a transposed projection"
        );

        // Untied: the existing lm_head arg becomes the transposed projection
        // instead of a fourth whole tensor.
        let mut untied = tied;
        untied.tie_word_embeddings = false;
        untied.projection_layout = ProjectionLayout::InOut;
        let specs = weight_specs_q(&untied, true);
        assert_eq!(
            specs[2],
            WeightSpec::Proj("lm_head.weight".to_string()),
            "the untied InOut head is the lm_head as a projection"
        );
        assert!(
            !specs
                .iter()
                .any(|spec| matches!(spec, WeightSpec::Whole(name) if name == "lm_head.weight")),
            "the packed path never declares a whole lm_head arg"
        );
    }

    /// issue #2891: a packed native head declares the packed triple for the
    /// decode dispatch and keeps the loader-dequantized transposed operand for
    /// prefill, so every graph kind shares one argument list.
    #[test]
    fn inout_packed_head_spec_is_the_raw_quantised_triple() {
        let mut tied = Config::llama_3_2_1b();
        tied.projection_layout = ProjectionLayout::InOut;
        tied.native_head = true;
        let specs = weight_specs_q(&tied, false);
        assert_eq!(
            &specs[2..5],
            &[
                WeightSpec::QuantRaw {
                    name: "model.embed_tokens.weight".to_string(),
                    part: QuantPart::Packed,
                },
                WeightSpec::QuantRaw {
                    name: "model.embed_tokens.scales".to_string(),
                    part: QuantPart::Scales,
                },
                WeightSpec::QuantRaw {
                    name: "model.embed_tokens.biases".to_string(),
                    part: QuantPart::Biases,
                },
            ],
            "the tied packed head re-reads the embed tensor's raw parts"
        );
        assert_eq!(
            specs[5],
            WeightSpec::Proj("model.embed_tokens.weight".to_string()),
            "the prefill operand follows the packed triple"
        );

        let mut untied = tied;
        untied.tie_word_embeddings = false;
        let specs = weight_specs_q(&untied, false);
        assert_eq!(
            specs[2],
            WeightSpec::QuantRaw {
                name: "lm_head.weight".to_string(),
                part: QuantPart::Packed,
            },
            "the untied packed head reads lm_head's raw parts"
        );
        assert_eq!(
            specs[5],
            WeightSpec::Proj("lm_head.weight".to_string()),
            "the untied prefill operand is the lm_head as a projection"
        );
    }

    #[test]
    fn phi4mm_weight_schema_uses_base_layers_and_complete_adapter_pairs() {
        let config = phi4_config();
        let specs = weight_specs_q(&config, false);
        let names = specs
            .iter()
            .map(WeightSpec::tensor_name)
            .collect::<Vec<_>>();
        for layer in 0..config.n_layers {
            let prefix = format!("model.layers.{layer}");
            for projection in [
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "mlp.gate_up_proj",
                "mlp.down_proj",
            ] {
                let stem = format!("{prefix}.{projection}");
                assert!(
                    names.contains(&format!("{stem}.base_layer.weight").as_str()),
                    "missing immutable base projection {stem}"
                );
                for adapter in ["speech", "vision"] {
                    assert!(names.contains(&format!("{stem}.lora_A.{adapter}.weight").as_str()));
                    assert!(names.contains(&format!("{stem}.lora_B.{adapter}.weight").as_str()));
                }
            }
        }
        assert_eq!(
            names.iter().filter(|name| name.contains(".lora_")).count(),
            config.n_layers * 4 * 2 * 2,
            "four projections x two adapters x complete A/B pairs per layer"
        );
        assert!(
            names
                .iter()
                .filter(|name| {
                    name.contains("qkv_proj")
                        || name.contains("o_proj")
                        || name.contains("gate_up_proj")
                        || name.contains("down_proj")
                })
                .all(|name| name.contains(".base_layer.") || name.contains(".lora_")),
            "Phi4MM must never resolve a mutable unwrapped projection"
        );
    }

    #[test]
    fn molmo2_uses_olmo_names_and_reversed_fused_swiglu_halves() {
        let config = Config::from_json_str(
            r#"{
                "model_type":"molmo2",
                "quantization":{"bits":8,"group_size":64},
                "text_config":{
                    "model_type":"molmo2_text","hidden_size":8,"intermediate_size":16,
                    "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
                    "head_dim":4,"layer_norm_eps":1e-6,"rope_theta":5000000,
                    "max_position_embeddings":32,"vocab_size":24,"hidden_act":"silu",
                    "use_qk_norm":true
                }
            }"#,
        )
        .expect("Molmo2 nested text config");
        assert_eq!(config.weight_scheme, crate::emitter::WeightScheme::Molmo2);
        assert!(config.fused_qkv && config.fused_gate_up);
        assert_eq!(
            config.qk_norm,
            Some(crate::emitter::QkNorm {
                per_head: true,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            })
        );
        let specs = weight_specs_q(&config, false);
        assert_eq!(specs[0].tensor_name(), "model.wte.embedding");
        assert_eq!(specs[1].tensor_name(), "model.ln_f.weight");
        assert_eq!(specs[2].tensor_name(), "lm_head.weight");
        assert!(matches!(
            &specs[4],
            WeightSpec::Rows { name, start: 16, end: 32 }
                if name == "model.blocks.0.mlp.ff_proj.weight"
        ));
        assert!(matches!(
            &specs[7],
            WeightSpec::Rows { name, start: 0, end: 16 }
                if name == "model.blocks.0.mlp.ff_proj.weight"
        ));
        assert!(
            specs
                .iter()
                .any(|spec| spec.tensor_name() == "model.blocks.0.self_attn.att_proj.weight")
        );
        assert!(
            specs
                .iter()
                .any(|spec| spec.tensor_name() == "model.blocks.0.self_attn.q_norm.weight")
        );
    }

    #[test]
    #[ignore = "requires PHI4MM_MODEL_DIR pointing at the pinned official checkpoint"]
    fn real_phi4mm_index_covers_decoder_and_complete_lora_schema() {
        let model_dir = std::path::PathBuf::from(
            std::env::var("PHI4MM_MODEL_DIR").expect("set PHI4MM_MODEL_DIR"),
        );
        let config = Config::from_json(&model_dir).expect("parse pinned Phi4MM config");
        let lora = config.phi4_lora.expect("Phi4MM LoRA contract");
        assert_eq!((lora.speech_rank, lora.vision_rank), (320, 256));
        assert_eq!((lora.speech_scale, lora.vision_scale), (2.0, 2.0));

        let index_path = model_dir.join("model.safetensors.index.json");
        let index: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&index_path).expect("read checkpoint index"),
        )
        .expect("parse checkpoint index");
        let weight_map = index["weight_map"].as_object().expect("weight_map object");
        let specs = weight_specs_q(&config, false);
        let missing = specs
            .iter()
            .map(WeightSpec::tensor_name)
            .filter(|name| !weight_map.contains_key(*name))
            .collect::<Vec<_>>();
        assert!(missing.is_empty(), "missing graph weights: {missing:?}");
        assert_eq!(
            specs
                .iter()
                .filter(|spec| spec.tensor_name().contains(".lora_"))
                .count(),
            512,
            "32 layers x 4 projections x 2 modes x A/B"
        );
    }

    /// The Llama family weight order is embed + norm (f32-resident `Whole`) then, per
    /// layer, the 7 linear projections as `Proj` (f16-resident-capable, issue #572)
    /// and the 2 norms as `Whole`, in the fixed order below. Names / order unchanged.
    #[test]
    fn weight_specs_llama_projections_are_proj_norms_are_whole() {
        let c = Config::llama_3_2_1b();
        let specs = weight_specs(&c);
        // Every projection weight (`*_proj.weight`) is `Proj`; embed / norm / the
        // per-layer norms are `Whole`. No fused rows or quant parts for plain Llama.
        for s in &specs {
            let n = s.tensor_name();
            match s {
                WeightSpec::Proj(_) => assert!(n.ends_with("_proj.weight"), "Proj {n}"),
                WeightSpec::Whole(_) => assert!(!n.ends_with("_proj.weight"), "Whole {n}"),
                other => panic!("unexpected spec {other:?}"),
            }
        }
        assert_eq!(specs.len(), 2 + 9 * c.n_layers);
        let names: Vec<&str> = specs.iter().map(WeightSpec::tensor_name).collect();
        assert_eq!(names[0], "model.embed_tokens.weight");
        assert_eq!(names[1], "model.norm.weight");
        assert_eq!(
            &names[2..11],
            &[
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.post_attention_layernorm.weight",
                "model.layers.0.mlp.up_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.o_proj.weight",
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.v_proj.weight",
            ]
        );
    }

    #[test]
    fn f32_to_f16_round_trips_every_finite_half() {
        // half_to_f32(h) is exactly representable, so packing it back must recover h
        // for every finite, non-NaN f16 pattern (signed zeros, subnormals, normals).
        for h in 0u16..=u16::MAX {
            if (h >> 10) & 0x1f == 0x1f {
                continue; // skip Inf / NaN (NaN is non-canonical); Inf covered below
            }
            assert_eq!(
                f32_to_f16_bits(half_to_f32(h)),
                h,
                "round-trip failed for f16 bits {h:#06x}"
            );
        }
    }

    #[test]
    fn f32_to_f16_rounds_ties_to_even_and_saturates() {
        // Exact tie between 1.0 (0x3c00, even mantissa) and its successor 0x3c01
        // rounds down to the even neighbour; the tie one step up rounds to 0x3c02.
        assert_eq!(
            f32_to_f16_bits((half_to_f32(0x3c00) + half_to_f32(0x3c01)) / 2.0),
            0x3c00
        );
        assert_eq!(
            f32_to_f16_bits((half_to_f32(0x3c01) + half_to_f32(0x3c02)) / 2.0),
            0x3c02
        );
        // Above the f16 max (65504) saturates to +/-Inf; f16 max itself is exact.
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(70000.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-70000.0), 0xfc00);
        // Signed zero.
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    }

    /// Phi3 row-slices the fused `qkv_proj` ([Q|K|V]) and `gate_up_proj` (gate then
    /// up) into the emitter's separate args, and is untied (`lm_head` after norm).
    #[test]
    fn weight_specs_phi3_row_slices_the_fused_projections() {
        let json = r#"{"model_type":"phi3","hidden_size":32,"num_attention_heads":4,
            "num_key_value_heads":2,"intermediate_size":64,"num_hidden_layers":1,
            "rms_norm_eps":1e-5,"rope_theta":1e4,"vocab_size":48,"tie_word_embeddings":false}"#;
        let c = Config::from_json_str(json).expect("phi3 parses");
        let specs = weight_specs(&c);
        assert_eq!(specs[2], WeightSpec::Whole("lm_head.weight".to_string()));
        let gu = "model.layers.0.mlp.gate_up_proj.weight".to_string();
        assert!(specs.contains(&WeightSpec::Rows {
            name: gu.clone(),
            start: 0,
            end: 64
        }));
        assert!(specs.contains(&WeightSpec::Rows {
            name: gu,
            start: 64,
            end: 128
        }));
        // qkv: q rows [0,32), k [32,48), v [48,64) (nq=4*8, nkv=2*8).
        let qkv = "model.layers.0.self_attn.qkv_proj.weight".to_string();
        assert!(specs.contains(&WeightSpec::Rows {
            name: qkv.clone(),
            start: 0,
            end: 32
        }));
        assert!(specs.contains(&WeightSpec::Rows {
            name: qkv.clone(),
            start: 32,
            end: 48
        }));
        assert!(specs.contains(&WeightSpec::Rows {
            name: qkv,
            start: 48,
            end: 64
        }));
        assert!(!specs.iter().any(|s| s.tensor_name().contains("q_proj")));
    }

    /// StarCoder2 uses the dense `c_fc`/`c_proj` MLP (no gate) and carries biases on
    /// the norms and every projection.
    #[test]
    fn weight_specs_starcoder2_dense_mlp_and_biases() {
        let json = r#"{"model_type":"starcoder2","hidden_size":32,"num_attention_heads":4,
            "num_key_value_heads":2,"intermediate_size":64,"num_hidden_layers":1,
            "norm_epsilon":1e-5,"rope_theta":1e4,"vocab_size":48,"use_bias":true}"#;
        let c = Config::from_json_str(json).expect("starcoder2 parses");
        let names: Vec<String> = weight_specs(&c)
            .iter()
            .map(|s| s.tensor_name().to_string())
            .collect();
        assert!(names.iter().any(|n| n.ends_with("mlp.c_fc.weight")));
        assert!(names.iter().any(|n| n.ends_with("mlp.c_proj.weight")));
        assert!(!names.iter().any(|n| n.ends_with("mlp.gate_proj.weight")));
        assert!(names.iter().any(|n| n == "model.norm.bias"));
        assert!(names.iter().any(|n| n.ends_with("input_layernorm.bias")));
        assert!(names.iter().any(|n| n.ends_with("self_attn.o_proj.bias")));
        assert!(names.iter().any(|n| n.ends_with("mlp.c_fc.bias")));
        assert!(names.iter().any(|n| n.ends_with("mlp.c_proj.bias")));
    }

    /// The `(loc, shape, element type)` of every weight argument of the
    /// graph's `@main`, in declaration order (the loader's upload order).
    fn main_weight_args(graph: &str) -> Vec<(String, Vec<usize>, String)> {
        let signature = graph
            .split("func.func public @main(")
            .nth(1)
            .and_then(|rest| rest.split(") -> ").next())
            .expect("graph has a public @main");
        let mut args = Vec::new();
        for segment in signature.split("%arg").skip(1) {
            let Some(ty) = segment.split("tensor<").nth(1) else {
                continue;
            };
            let ty = ty.split('>').next().unwrap_or_default();
            let Some(loc) = segment.split("loc(\"").nth(1) else {
                continue;
            };
            let loc = loc.split("\")").next().unwrap_or_default();
            if !loc.starts_with("params[") {
                continue;
            }
            let mut parts: Vec<&str> = ty.split('x').collect();
            let elt = parts.pop().unwrap_or_default().to_string();
            let shape = parts
                .iter()
                .map(|d| d.parse().expect("static dim"))
                .collect();
            args.push((loc.to_string(), shape, elt));
        }
        args
    }

    /// Issues #3364 / #3362 / #2859: in every family, each weight argument the
    /// emitter declares must match what the loader uploads for its spec. The
    /// `OutIn` graphs (the gated batch engine) upload every tensor in its
    /// checkpoint layout, so their declarations are the checkpoint shapes; the
    /// `InOut` loader transposes exactly the `Proj` / `Rows` specs and keeps
    /// every other spec as stored, and it uploads only `Proj` / `Rows` specs
    /// f16-resident. StarCoder2's `c_fc` was a `Whole` spec declared through
    /// `take_weight`, so the CLI failed with `expected 3072x12288, actual
    /// 12288x3072` (local-task) and an f16 vs f32 mismatch (cuda).
    #[test]
    fn every_family_declares_weights_the_way_the_loader_uploads_them() {
        let youtu = r#"{"model_type":"youtu_vl","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,
            "vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":500000,
            "kv_lora_rank":12,"q_lora_rank":24,"qk_nope_head_dim":8,
            "qk_rope_head_dim":4,"v_head_dim":6,"rope_interleave":true,
            "tie_word_embeddings":true,"attention_bias":false,"mlp_bias":false}"#;
        let mamba2 = r#"{"model_type":"mamba2","hidden_size":16,"num_hidden_layers":2,
            "vocab_size":40,"num_heads":4,"head_dim":8,"state_size":16,"n_groups":2,
            "conv_kernel":4,"expand":2,"use_conv_bias":true,"use_bias":false,
            "layer_norm_epsilon":1e-05,"chunk_size":256,"rms_norm":true,
            "hidden_act":"silu","tie_word_embeddings":true}"#;
        let families: Vec<(&str, String)> = vec![
            (
                "cohere",
                include_str!("../assets/cohere/config.json").into(),
            ),
            (
                "cohere2",
                include_str!("../assets/cohere2/config.json").into(),
            ),
            (
                "exaone",
                include_str!("../assets/exaone/config.json").into(),
            ),
            (
                "granite",
                include_str!("../assets/granite/config.json").into(),
            ),
            (
                "internlm3",
                include_str!("../assets/internlm3/config.json").into(),
            ),
            (
                "llama",
                include_str!("../assets/llama-3.2-1b/config.json").into(),
            ),
            ("mimo", include_str!("../assets/mimo/config.json").into()),
            (
                "minicpm",
                include_str!("../assets/minicpm/config.json").into(),
            ),
            (
                "olmoe",
                include_str!("../assets/olmoe-tiny/config.json").into(),
            ),
            ("phi3", include_str!("../assets/phi3/config.json").into()),
            (
                "qwen2",
                include_str!("../assets/qwen2.5-0.5b/config.json").into(),
            ),
            (
                "qwen2_moe",
                include_str!("../assets/qwen2-moe-tiny/config.json").into(),
            ),
            (
                "qwen3_moe",
                include_str!("../assets/qwen3-moe-tiny/config.json").into(),
            ),
            (
                "seed_oss",
                include_str!("../assets/seed_oss/config.json").into(),
            ),
            (
                "stablelm",
                include_str!("../assets/stablelm/config.json").into(),
            ),
            (
                "starcoder2",
                include_str!("../assets/starcoder2/config.json").into(),
            ),
            ("youtu_vl", youtu.into()),
            ("mamba2", mamba2.into()),
            (
                "falcon_h1",
                include_str!("../assets/falcon_h1/config.json").into(),
            ),
            (
                "plamo2",
                include_str!("../assets/plamo2/config.json").into(),
            ),
            ("jamba", include_str!("../assets/jamba/config.json").into()),
            // The dense family table rows (#4194).
            (
                "mistral",
                include_str!("../assets/mistral/config.json").into(),
            ),
            (
                "ernie4_5",
                include_str!("../assets/ernie4_5/config.json").into(),
            ),
            (
                "exaone4",
                include_str!("../assets/exaone4/config.json").into(),
            ),
            (
                "hunyuan_v1_dense",
                include_str!("../assets/hunyuan_v1_dense/config.json").into(),
            ),
            ("olmo", include_str!("../assets/olmo/config.json").into()),
            ("glm4", include_str!("../assets/glm4/config.json").into()),
            (
                "gemma4",
                include_str!("../assets/gemma4/config.json").into(),
            ),
        ];
        for (family, json) in &families {
            let base = Config::from_json_str(json)
                .unwrap_or_else(|e| panic!("{family}: {e}"))
                .with_context_capacity(16)
                .expect("context capacity");
            assert_layouts_agree(family, &base);
        }
    }

    fn assert_layouts_agree(family: &str, base: &Config) {
        use crate::emitter::{
            Precision, emit_decode_ragged_with, emit_decode_with, emit_prefill_with,
        };
        type Emit = fn(&Config, Precision) -> Option<String>;
        let kinds: [(&str, Emit); 3] = [
            ("prefill", |c, p| Some(emit_prefill_with(c, false, p))),
            ("decode", |c, p| Some(emit_decode_with(c, false, p))),
            ("ragged", |c, p| {
                emit_decode_ragged_with(c, 2, false, p).ok()
            }),
        ];
        let mut outin = base.clone();
        outin.projection_layout = ProjectionLayout::OutIn;
        let mut inout = base.clone();
        inout.projection_layout = ProjectionLayout::InOut;
        for (kind, emit) in kinds {
            let Some(reference) = emit(&outin, Precision::F32) else {
                continue;
            };
            // The checkpoint shape of every tensor, keyed by its argument.
            let checkpoint: std::collections::HashMap<String, Vec<usize>> =
                main_weight_args(&reference)
                    .into_iter()
                    .map(|(loc, shape, _)| (loc, shape))
                    .collect();
            for precision in [Precision::F32, Precision::F16] {
                for c in [&outin, &inout] {
                    let layout = c.projection_layout;
                    let Some(graph) = emit(c, precision) else {
                        continue;
                    };
                    let args = main_weight_args(&graph);
                    let specs = weight_specs(c);
                    assert_eq!(
                        args.len(),
                        specs.len(),
                        "{family} {kind} {layout:?}: one weight arg per spec"
                    );
                    let resident_f16 = precision == Precision::F16 && c.supports_f16_resident();
                    for ((loc, shape, elt), spec) in args.iter().zip(&specs) {
                        let projection =
                            matches!(spec, WeightSpec::Proj(_) | WeightSpec::Rows { .. });
                        // The tied InOut head reads the embedding tensor again.
                        let stored = checkpoint
                            .get(loc)
                            .or_else(|| checkpoint.get("params['embed']"))
                            .unwrap_or_else(|| {
                                panic!("{family} {kind}: no checkpoint shape for {loc}")
                            });
                        let uploaded: Vec<usize> =
                            if projection && matches!(layout, ProjectionLayout::InOut) {
                                stored.iter().rev().copied().collect()
                            } else {
                                stored.clone()
                            };
                        assert_eq!(
                            shape,
                            &uploaded,
                            "{family} {kind} {layout:?} {precision:?}: {loc} ({}) is declared \
                             {shape:?} but the loader uploads {uploaded:?}",
                            spec.tensor_name()
                        );
                        let uploaded_elt = if projection && resident_f16 {
                            "f16"
                        } else {
                            "f32"
                        };
                        assert_eq!(
                            elt,
                            uploaded_elt,
                            "{family} {kind} {layout:?} {precision:?}: {loc} ({}) is declared \
                             {elt} but the loader uploads {uploaded_elt}",
                            spec.tensor_name()
                        );
                    }
                }
            }
        }
    }

    /// Cohere is tied, LayerNorm (no norm bias), parallel (no post-attn norm).
    #[test]
    fn weight_specs_cohere_is_tied_parallel_no_post_norm() {
        let json = r#"{"model_type":"cohere","hidden_size":32,"num_attention_heads":4,
            "num_key_value_heads":2,"intermediate_size":64,"num_hidden_layers":1,
            "layer_norm_eps":1e-5,"rope_theta":1e4,"vocab_size":48,"logit_scale":0.25}"#;
        let c = Config::from_json_str(json).expect("cohere parses");
        let names: Vec<String> = weight_specs(&c)
            .iter()
            .map(|s| s.tensor_name().to_string())
            .collect();
        assert!(!names.iter().any(|n| n == "lm_head.weight"), "tied");
        assert!(
            !names.iter().any(|n| n.contains("post_attention_layernorm")),
            "parallel"
        );
        assert!(
            !names.iter().any(|n| n == "model.norm.bias"),
            "no norm bias"
        );
        assert!(
            names.iter().any(|n| n.ends_with("mlp.gate_proj.weight")),
            "gated"
        );
    }

    /// Qwen3-MoE / OLMoE (issue #501) name their per-layer expert bank on the `mlp`
    /// prefix, matching the mlx-lm `switch_mlp` stacking a real checkpoint uses
    /// (`model.layers.0.mlp.gate.weight`, `model.layers.0.mlp.switch_mlp.*_proj.weight`),
    /// alongside the q/k norms; they add no shared-expert tensor, no dense
    /// `mlp.{gate,up,down}_proj`, and no q/k/v bias.
    #[test]
    fn weight_specs_qwen3_moe_and_olmoe_name_the_expert_bank() {
        let qwen3 = r#"{"model_type":"qwen3_moe","hidden_size":8,"num_attention_heads":3,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"moe_intermediate_size":12,
            "num_hidden_layers":1,"num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true,
            "rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":10,"tie_word_embeddings":false}"#;
        let olmoe = r#"{"model_type":"olmoe","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":12,"num_hidden_layers":1,
            "num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true,"rms_norm_eps":1e-6,
            "rope_theta":5e5,"vocab_size":10,"tie_word_embeddings":false}"#;
        for (name, json) in [("qwen3_moe", qwen3), ("olmoe", olmoe)] {
            let c = Config::from_json_str(json).unwrap_or_else(|e| panic!("{name}: {e}"));
            let names: Vec<String> = weight_specs(&c)
                .iter()
                .map(|s| s.tensor_name().to_string())
                .collect();
            let has = |n: &str| names.iter().any(|x| x == n);
            assert!(has("model.layers.0.mlp.gate.weight"), "{name}: router");
            assert!(
                has("model.layers.0.mlp.switch_mlp.gate_proj.weight")
                    && has("model.layers.0.mlp.switch_mlp.up_proj.weight")
                    && has("model.layers.0.mlp.switch_mlp.down_proj.weight"),
                "{name}: stacked switch_mlp experts"
            );
            assert!(
                has("model.layers.0.self_attn.q_norm.weight")
                    && has("model.layers.0.self_attn.k_norm.weight"),
                "{name}: q/k norms"
            );
            assert!(
                !names.iter().any(|n| n.contains("shared_expert")),
                "{name}: no shared expert"
            );
            assert!(
                !has("model.layers.0.mlp.gate_proj.weight")
                    && !has("model.layers.0.mlp.up_proj.weight")
                    && !has("model.layers.0.mlp.down_proj.weight"),
                "{name}: no dense MLP tensor on a MoE layer"
            );
            assert!(
                !names.iter().any(|n| n.contains("q_proj.bias")),
                "{name}: no q/k/v bias"
            );
        }
    }

    /// `slice_expert_rows` takes the same row band of every expert of a
    /// stacked bank and rejects an out-of-range band or a mis-sized buffer.
    #[test]
    fn slice_expert_rows_takes_the_band_of_every_expert() {
        // 2 experts x 4 rows x 2 cols.
        let buf: Vec<f32> = (0..16).map(|x| x as f32).collect();
        assert_eq!(
            slice_expert_rows(&buf, &[2, 4, 2], 0, 2).unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]
        );
        assert_eq!(
            slice_expert_rows(&buf, &[2, 4, 2], 2, 4).unwrap(),
            vec![4.0, 5.0, 6.0, 7.0, 12.0, 13.0, 14.0, 15.0]
        );
        assert!(slice_expert_rows(&buf, &[2, 4, 2], 3, 5).is_err());
        assert!(slice_expert_rows(&buf, &[4, 4], 0, 1).is_err());
        assert!(slice_expert_rows(&buf, &[2, 4, 3], 0, 1).is_err());
        // An empty band per expert is refused, not a chunking panic.
        assert!(slice_expert_rows(&[], &[2, 0, 2], 0, 0).is_err());
        assert!(slice_expert_rows(&[], &[2, 4, 0], 0, 1).is_err());
    }

    /// `slice_rows` extracts a row band of a row-major `[out, in]` buffer and
    /// rejects an out-of-range band or a non-divisible length.
    #[test]
    fn slice_rows_extracts_the_row_band() {
        let buf: Vec<f32> = (0..8).map(|x| x as f32).collect(); // 4 rows x 2 cols
        assert_eq!(slice_rows(&buf, 4, 1, 3).unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
        assert!(slice_rows(&buf, 4, 2, 5).is_err());
        assert!(slice_rows(&buf, 3, 0, 1).is_err());
    }

    /// The projection transpose moves `[out, in]` to `[in, out]` exactly.
    #[test]
    fn transpose_projection_moves_the_out_axis_last() {
        // 2 rows (out) x 3 cols (in), row-major.
        let buf = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            transpose_projection(&buf, 2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        // A larger-than-block shape keeps every element in its transposed slot.
        let (out, in_) = (40, 70);
        let buf: Vec<f32> = (0..out * in_).map(|x| x as f32).collect();
        let t = transpose_projection(&buf, out, in_);
        for o in 0..out {
            for i in 0..in_ {
                assert_eq!(t[i * out + o], buf[o * in_ + i]);
            }
        }
    }

    /// issue #2961: banding rows over threads never changes which element a
    /// row index maps to, for band counts that do and do not divide the rows.
    #[test]
    fn fill_rows_parallel_matches_the_serial_fill_for_every_thread_count() {
        let (rows, row_len) = (37usize, 5usize);
        let fill = |first_row: usize, band: &mut [u32]| {
            for (r, row) in band.chunks_exact_mut(row_len).enumerate() {
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = ((first_row + r) * 1000 + c) as u32;
                }
            }
        };
        let mut serial = vec![0u32; rows * row_len];
        fill(0, &mut serial);
        for threads in [1, 2, 3, 7, 16, 37, 64] {
            let mut banded = vec![u32::MAX; rows * row_len];
            fill_rows_parallel(&mut banded, row_len, threads, fill);
            assert_eq!(banded, serial, "threads = {threads}");
        }
        // Degenerate shapes take the serial path instead of dividing by zero.
        let mut empty: Vec<u32> = Vec::new();
        fill_rows_parallel(&mut empty, 0, 8, |_, band| assert!(band.is_empty()));
    }

    /// Small tensors stay on the calling thread; large ones are capped.
    #[test]
    fn conversion_threads_is_serial_below_the_threshold_and_capped_above() {
        assert_eq!(conversion_threads(0), 1);
        assert_eq!(conversion_threads(PARALLEL_MIN_ELEMENTS - 1), 1);
        let large = conversion_threads(PARALLEL_MIN_ELEMENTS);
        assert!((1..=PARALLEL_MAX_THREADS).contains(&large));
    }

    /// issue #2961: at a size that takes the threaded path, the three load-time
    /// conversions return exactly what a serial element-by-element reference
    /// computes. 1024 x 1088 is above the threshold and not a multiple of the
    /// transpose block or of a typical band count.
    #[test]
    fn threaded_conversions_are_bit_identical_to_the_serial_reference() {
        let (out, in_packed, bits, group) = (1024usize, 136usize, 4usize, 64usize);
        let in_ = in_packed * (32 / bits);
        assert!(out * in_ >= PARALLEL_MIN_ELEMENTS);
        let n_groups = in_ / group;
        // A fixed LCG, so the test needs no RNG dependency and is reproducible.
        let mut state = 0x2961_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let packed: Vec<u8> = (0..out * in_packed)
            .flat_map(|_| next().to_le_bytes())
            .collect();
        // Finite f16 scales and biases with varied exponents and signs.
        let half = |value: u32| {
            let bits = (value as u16) & 0x7FFF;
            let exponent = 10 + (bits >> 10) % 8;
            (((value >> 16) as u16 & 0x8000) | (exponent << 10) | (bits & 0x03FF)).to_le_bytes()
        };
        let scales: Vec<u8> = (0..out * n_groups).flat_map(|_| half(next())).collect();
        let biases: Vec<u8> = (0..out * n_groups).flat_map(|_| half(next())).collect();

        let w = dequantize_affine(
            &packed, &scales, &biases, out, in_packed, bits, group, false,
        )
        .unwrap();
        let s = f16_to_f32(&scales);
        let b = f16_to_f32(&biases);
        let mut reference = vec![0f32; out * in_];
        for o in 0..out {
            for i in 0..in_ {
                let word = (o * in_packed + i / 8) * 4;
                let u = u32::from_le_bytes(packed[word..word + 4].try_into().unwrap());
                let q = ((u >> (4 * (i % 8))) & 0xF) as f32;
                reference[o * in_ + i] =
                    q * s[o * n_groups + i / group] + b[o * n_groups + i / group];
            }
        }
        assert!(
            w.iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "dequantize_affine differs from the serial reference"
        );

        let packed_f16 = pack_f16(&w);
        assert!(
            packed_f16
                .iter()
                .zip(&reference)
                .all(|(&a, &b)| a == f32_to_f16_bits(b)),
            "pack_f16 differs from the serial reference"
        );

        let t = transpose_projection(&w, out, in_);
        for o in (0..out).step_by(7) {
            for i in 0..in_ {
                assert_eq!(t[i * out + o].to_bits(), reference[o * in_ + i].to_bits());
            }
        }
        assert_eq!(t.len(), reference.len());
    }

    /// f16 widening is exact against `f32 as` for representative values: zero, one,
    /// a fraction, a negative, the max normal, and a subnormal.
    #[test]
    fn half_to_f32_matches_reference_values() {
        // (f16 bits, expected f32) pairs.
        let cases: [(u16, f32); 7] = [
            (0x0000, 0.0),            // +0
            (0x8000, -0.0),           // -0
            (0x3c00, 1.0),            // 1.0
            (0x3800, 0.5),            // 0.5
            (0xc000, -2.0),           // -2.0
            (0x7bff, 65504.0),        // max normal f16
            (0x0001, 2f32.powi(-24)), // smallest positive subnormal
        ];
        for (bits, want) in cases {
            let got = half_to_f32(bits);
            assert_eq!(got, want, "f16 {bits:#06x} -> {got} != {want}");
        }
    }

    /// inf / nan f16 encodings widen to f32 inf / nan.
    #[test]
    fn half_to_f32_handles_inf_and_nan() {
        assert!(half_to_f32(0x7c00).is_infinite() && half_to_f32(0x7c00) > 0.0);
        assert!(half_to_f32(0xfc00).is_infinite() && half_to_f32(0xfc00) < 0.0);
        assert!(half_to_f32(0x7e00).is_nan());
    }

    /// The byte converters round-trip a little-endian buffer of two values.
    #[test]
    fn f16_byte_buffer_widens_both_lanes() {
        // 1.0 (0x3c00) then -2.0 (0xc000), little-endian.
        let bytes = [0x00, 0x3c, 0x00, 0xc0];
        assert_eq!(f16_to_f32(&bytes), vec![1.0, -2.0]);
    }

    /// bf16 widening keeps the high 16 bits (1.0 -> 0x3f80).
    #[test]
    fn bf16_byte_buffer_widens() {
        let bytes = [0x80, 0x3f]; // bf16 1.0, little-endian
        assert_eq!(bf16_to_f32(&bytes), vec![1.0]);
    }

    /// f32 passthrough reinterprets 4-byte lanes.
    #[test]
    fn f32_passthrough_reinterprets() {
        let bytes = 1.5f32.to_le_bytes();
        assert_eq!(f32_le_to_f32(&bytes), vec![1.5]);
    }

    /// 4-bit affine dequant on a hand-built row: one u32 packs eight nibbles
    /// 1..=8 (low-order first), two groups of 4 with scale/bias (2.0, +10) and
    /// (0.5, -1), so `q*scale + bias` is exact.
    #[test]
    fn dequantize_affine_recovers_hand_example() {
        // u32 = 0x8765_4321 -> nibbles [1,2,3,4,5,6,7,8] low-order first.
        let packed = [0x21u8, 0x43, 0x65, 0x87];
        let scales = [0x00u8, 0x40, 0x00, 0x38]; // f16 [2.0, 0.5]
        let biases = [0x00u8, 0x49, 0x00, 0xBC]; // f16 [10.0, -1.0]
        let w = dequantize_affine(&packed, &scales, &biases, 1, 1, 4, 4, false).unwrap();
        assert_eq!(w, vec![12.0, 14.0, 16.0, 18.0, 1.5, 2.0, 2.5, 3.0]);
    }

    /// BF16 scales/biases (as emitted by e.g. Qwen3 / Qwen3-MoE MLX 4-bit
    /// checkpoints) dequantize identically to the F16 hand example: the loader
    /// accepts either 16-bit float format for the affine scale/bias. The values
    /// 2.0 / 0.5 / 10.0 / -1.0 are exact in bf16, so the recovered row is unchanged.
    #[test]
    fn dequantize_affine_accepts_bf16_scales() {
        let packed = [0x21u8, 0x43, 0x65, 0x87];
        let scales = [0x00u8, 0x40, 0x00, 0x3F]; // bf16 [2.0, 0.5]
        let biases = [0x20u8, 0x41, 0x80, 0xBF]; // bf16 [10.0, -1.0]
        let w = dequantize_affine(&packed, &scales, &biases, 1, 1, 4, 4, true).unwrap();
        assert_eq!(w, vec![12.0, 14.0, 16.0, 18.0, 1.5, 2.0, 2.5, 3.0]);
    }

    #[test]
    fn gemma3n_bf16_affine_rounds_multiply_before_adding_bias() {
        // This projection group is a double-rounding counterexample: rounding
        // only after q*scale+bias gives BF16 0xbc52, while MLX CUDA stores the
        // BF16 product before the BF16 addition and therefore yields 0xbc50.
        let packed = 10u32.to_le_bytes();
        let scale = 0xbbd2_u16.to_le_bytes();
        let bias = 0x3d52_u16.to_le_bytes();
        let sequential =
            dequantize_affine_bf16_sequential(&packed, &scale, &bias, 1, 1, 4, 8).unwrap();
        assert_eq!(sequential[0].to_bits(), 0xbc50_0000);

        let fused =
            round_bf16_f32(10.0 * f32::from_bits(0xbbd2_0000) + f32::from_bits(0x3d52_0000));
        assert_eq!(fused.to_bits(), 0xbc52_0000);
        assert_ne!(sequential[0], fused);
    }

    #[test]
    fn gemma3n_bf16_affine_lut_matches_scalar_reference_across_groups() {
        let packed = [0x21u8, 0x43, 0x65, 0x87];
        let scale_values = [f32::from_bits(0xbbfb_0000), f32::from_bits(0x3b7c_0000)];
        let bias_values = [f32::from_bits(0x3d7b_0000), f32::from_bits(0xbd00_0000)];
        let bf16_bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|value| (((*value).to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let scales = bf16_bytes(&scale_values);
        let biases = bf16_bytes(&bias_values);
        let got = dequantize_affine_bf16_sequential(&packed, &scales, &biases, 1, 1, 4, 4).unwrap();
        let expected = (1..=8)
            .enumerate()
            .map(|(input, quantized)| {
                let group = input / 4;
                let scaled = round_bf16_f32(quantized as f32 * scale_values[group]);
                round_bf16_f32(scaled + bias_values[group])
            })
            .collect::<Vec<_>>();
        assert_eq!(got, expected);
    }

    /// 8-bit affine dequant: one u32 packs four bytes 10/20/30/40 (low-order
    /// first), two groups of 2 with scale/bias (2.0, +10) and (0.5, -1), so
    /// `q*scale + bias` is exact. Exercises the `bits = 8` (`per_u32 = 4`) path.
    #[test]
    fn dequantize_affine_8bit_recovers_hand_example() {
        // u32 = 0x281E_140A -> bytes [10, 20, 30, 40] low-order first.
        let packed = [0x0Au8, 0x14, 0x1E, 0x28];
        let scales = [0x00u8, 0x40, 0x00, 0x38]; // f16 [2.0, 0.5]
        let biases = [0x00u8, 0x49, 0x00, 0xBC]; // f16 [10.0, -1.0]
        let w = dequantize_affine(&packed, &scales, &biases, 1, 1, 8, 2, false).unwrap();
        assert_eq!(w, vec![30.0, 50.0, 14.0, 19.0]);
    }

    #[test]
    fn dequantize_affine_accepts_molmo2_f32_metadata() {
        let packed = [0x0Au8, 0x14, 0x1E, 0x28];
        let scales = [2.0f32, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let biases = [10.0f32, -1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let w = dequantize_affine_f32(&packed, &scales, &biases, 1, 1, 8, 2).unwrap();
        assert_eq!(w, vec![30.0, 50.0, 14.0, 19.0]);
    }

    /// A packed buffer whose size disagrees with `[out, in_packed]` is rejected.
    #[test]
    fn dequantize_affine_rejects_size_mismatch() {
        let packed = [0u8; 4];
        let sb = [0u8; 4];
        assert!(dequantize_affine(&packed, &sb, &sb, 2, 1, 4, 4, false).is_err());
    }

    /// The stacked (rank-3) expert dequant is exactly the per-expert dequant
    /// concatenated: two experts, each the 4-bit hand example, yield that row
    /// twice. Exercises the `[experts, out, in_packed]` slab strides (issue #500).
    #[test]
    fn dequantize_affine_stacked_concatenates_expert_slabs() {
        // One expert's inputs (the `dequantize_affine_recovers_hand_example` row).
        let packed1 = [0x21u8, 0x43, 0x65, 0x87];
        let scales1 = [0x00u8, 0x40, 0x00, 0x38]; // f16 [2.0, 0.5]
        let biases1 = [0x00u8, 0x49, 0x00, 0xBC]; // f16 [10.0, -1.0]
        let one = dequantize_affine(&packed1, &scales1, &biases1, 1, 1, 4, 4, false).unwrap();

        // Stack two identical experts.
        let packed: Vec<u8> = packed1.iter().chain(&packed1).copied().collect();
        let scales: Vec<u8> = scales1.iter().chain(&scales1).copied().collect();
        let biases: Vec<u8> = biases1.iter().chain(&biases1).copied().collect();
        let stacked =
            dequantize_affine_stacked(&packed, &scales, &biases, 2, 1, 1, 4, 4, false).unwrap();

        let mut expected = one.clone();
        expected.extend_from_slice(&one);
        assert_eq!(stacked, expected);
        assert_eq!(stacked.len(), 2 * 8, "two experts x eight recovered values");
    }

    /// An F32-metadata bank (the LFM2-MoE conversions, issue #4200) decodes as
    /// its experts decoded one by one, with 4-byte scale and bias strides.
    #[test]
    fn dequantize_affine_stacked_f32_concatenates_expert_slabs() {
        let packed1 = [0x21u8, 0x43, 0x65, 0x87];
        let f32s = |v: [f32; 2]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (scales1, biases1) = (f32s([2.0, 0.5]), f32s([10.0, -1.0]));
        let one = dequantize_affine_f32(&packed1, &scales1, &biases1, 1, 1, 4, 4).unwrap();
        let (scales2, biases2) = (f32s([1.0, 3.0]), f32s([0.0, 2.0]));
        let two = dequantize_affine_f32(&packed1, &scales2, &biases2, 1, 1, 4, 4).unwrap();
        let packed: Vec<u8> = packed1.iter().chain(&packed1).copied().collect();
        let scales: Vec<u8> = scales1.iter().chain(&scales2).copied().collect();
        let biases: Vec<u8> = biases1.iter().chain(&biases2).copied().collect();
        let stacked =
            dequantize_affine_stacked_f32(&packed, &scales, &biases, 2, 1, 1, 4, 4).unwrap();
        assert_eq!(stacked, [one, two].concat());
        // A 16-bit-sized metadata plane is refused for the F32 bank.
        assert!(
            dequantize_affine_stacked_f32(&packed, &scales[..8], &biases[..8], 2, 1, 1, 4, 4)
                .is_err()
        );
    }

    /// A stacked buffer whose size disagrees with `[experts, out, in_packed]` is
    /// rejected, so a mis-shaped expert bank fails loudly rather than mis-loading.
    #[test]
    fn dequantize_affine_stacked_rejects_size_mismatch() {
        let packed = [0u8; 4]; // one expert's worth, but experts = 2 declared
        let sb = [0u8; 4];
        assert!(dequantize_affine_stacked(&packed, &sb, &sb, 2, 1, 1, 4, 4, false).is_err());
    }

    /// The issue #516 packed path expands each of the 7 per-layer projections into
    /// three consecutive `QuantRaw` specs (packed `.weight`, then `.scales`, then
    /// `.biases`), while embed / norms stay single `Whole` specs. This is the loader
    /// contract that must mirror the emitter's `take_weight` 3-args-per-projection so
    /// the uploaded buffers line up with the graph args. `quant = false` is the
    /// legacy all-`Whole` order (byte-identical to before), so the packed path is
    /// purely additive.
    #[test]
    fn weight_specs_q_packed_expands_projections_to_triples() {
        let c = Config::llama_3_2_1b();
        let specs = weight_specs_q(&c, true);
        // embed + final_norm remain single f32 tensors (not quantized in the v1 path).
        assert_eq!(
            specs[0],
            WeightSpec::Whole("model.embed_tokens.weight".into())
        );
        assert_eq!(specs[1], WeightSpec::Whole("model.norm.weight".into()));
        let packed = specs
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    WeightSpec::QuantRaw {
                        part: QuantPart::Packed,
                        ..
                    }
                )
            })
            .count();
        let scales = specs
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    WeightSpec::QuantRaw {
                        part: QuantPart::Scales,
                        ..
                    }
                )
            })
            .count();
        let biases = specs
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    WeightSpec::QuantRaw {
                        part: QuantPart::Biases,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(packed, 7 * c.n_layers, "7 packed projections per layer");
        assert_eq!(scales, packed, "one scales part per packed weight");
        assert_eq!(biases, packed, "one biases part per packed weight");
        // The three parts of a projection are consecutive and share the tensor stem.
        let i = specs
            .iter()
            .position(|s| matches!(s, WeightSpec::QuantRaw { name, part: QuantPart::Packed } if name.ends_with("q_proj.weight")))
            .expect("a packed q_proj part");
        assert!(
            matches!(&specs[i + 1], WeightSpec::QuantRaw { name, part: QuantPart::Scales } if name.ends_with("q_proj.scales"))
        );
        assert!(
            matches!(&specs[i + 2], WeightSpec::QuantRaw { name, part: QuantPart::Biases } if name.ends_with("q_proj.biases"))
        );
        // quant = false is the unquantized layout: projections are `Proj` (issue
        // #572), everything else `Whole`, and there are no packed parts (the packed
        // path is purely additive).
        assert!(
            weight_specs_q(&c, false)
                .iter()
                .all(|s| matches!(s, WeightSpec::Whole(_) | WeightSpec::Proj(_))),
            "unquantized layout has no packed parts"
        );
    }
}

#[cfg(test)]
#[path = "weights_phi4_lora_tests.rs"]
mod phi4_lora_layout_tests;
