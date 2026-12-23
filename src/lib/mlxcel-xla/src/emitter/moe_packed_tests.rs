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

//! Structural tests for the packed MoE expert bank (issue #3585).

use super::builder::{PACKED_EXPERTS_ENV, Precision, packed_experts_with_override};
use super::config::{Config, ExpertAct, MoeConfig, MoeScoring};
use super::model::emit_moe_probe_dispatch;
use super::moe::MoeDispatch;
use super::moe_packed::{PREFILL_CHUNK_BYTES, prefill_chunk_experts};
use super::{emit_decode, emit_decode_ragged, emit_prefill};
use crate::weights::{QuantPart, WeightSpec, weight_specs};

const QWEN2_PACKED: &str = include_str!("../../assets/qwen2-moe-packed-tiny/config.json");
const NEMOTRON_PACKED: &str = include_str!("../../assets/nemotron-h-packed-tiny/config.json");

const GPT_OSS_MXFP4: &str = include_str!("../../assets/gpt-oss-mxfp4-tiny/config.json");

fn config(json: &str, packed: bool) -> Config {
    let mut c = Config::from_json_str(json).expect("fixture config parses");
    c.declare_packed_experts(packed);
    c
}

/// The same config without its `quantization` block: what the f32 bank sees.
fn unquantized(json: &str) -> Config {
    let mut c = Config::from_json_str(json).expect("fixture config parses");
    c.quantization = None;
    c
}

fn arg_count(mlir: &str) -> usize {
    mlir.matches("loc(\"").count()
}

/// Every graph an engine compiles for `c`.
fn graphs(c: &Config) -> Vec<String> {
    vec![
        emit_prefill(c, true),
        emit_prefill(c, false),
        emit_decode(c, true),
        emit_decode_ragged(c, 4, false).expect("ragged decode emits"),
    ]
}

/// Packed projections per MoE layer: the routed gate (SwiGLU) / up / down, plus
/// the shared expert's.
fn packed_projections(c: &Config) -> usize {
    let m = c.moe.as_ref().expect("MoE config");
    let per_bank = m.expert_act.projections();
    let moe_layers = (0..c.n_layers).filter(|&li| c.is_moe_layer(li)).count();
    moe_layers * per_bank * (1 + usize::from(m.shared.is_some()))
}

/// With the flag off, a quantized MoE checkpoint emits exactly what the f32
/// bank emits (the bank is dequantized at load), so every existing golden and
/// every quantized MoE checkpoint run with the feature off is unchanged.
#[test]
fn flag_off_quantized_moe_is_byte_identical_to_the_f32_bank() {
    for json in [QWEN2_PACKED, NEMOTRON_PACKED, GPT_OSS_MXFP4] {
        let off = config(json, false);
        assert!(!off.packed_expert_bank());
        for (q, f) in graphs(&off).iter().zip(graphs(&unquantized(json))) {
            assert_eq!(q, &f, "the off path ignores the quantization block");
        }
        assert_eq!(weight_specs(&off), weight_specs(&unquantized(json)));
    }
}

/// The flag needs a quantized MoE config: an unquantized checkpoint never packs.
#[test]
fn gate_requires_a_quantized_moe_config() {
    let mut c = unquantized(QWEN2_PACKED);
    c.packed_experts = true;
    assert!(!c.supports_packed_experts());
    assert!(!c.packed_expert_bank());
    for (on, off) in graphs(&c).iter().zip(graphs(&unquantized(QWEN2_PACKED))) {
        assert_eq!(on, &off);
    }
    let packed = config(QWEN2_PACKED, true);
    assert!(packed.supports_packed_experts() && packed.packed_expert_bank());
    // The projection path's gate stays off for MoE: only the bank packs.
    assert!(!packed.supports_packed_quant());
}

/// The emitter's args and the loader's specs grow by the same extra parts per
/// packed projection (scales and biases, or mxfp4 scales alone), so the uploaded buffers line up with the graph.
#[test]
fn packed_args_mirror_the_loader_specs() {
    for (json, parts) in [(QWEN2_PACKED, 2), (NEMOTRON_PACKED, 2), (GPT_OSS_MXFP4, 1)] {
        let on = config(json, true);
        let off = config(json, false);
        let extra = parts * packed_projections(&on);
        assert_eq!(weight_specs(&on).len() - weight_specs(&off).len(), extra);
        for (a, b) in graphs(&on).iter().zip(graphs(&off)) {
            assert_eq!(arg_count(a) - arg_count(&b), extra);
        }
    }
}

/// Each packed projection replaces its `Whole` spec in place with the triple
/// packed / scales / biases; the router stays a `Whole` f32 tensor.
#[test]
fn packed_specs_replace_each_expert_tensor_in_place() {
    let specs = weight_specs(&config(QWEN2_PACKED, true));
    let at = specs
        .iter()
        .position(|s| s.tensor_name() == "model.layers.0.mlp.gate.weight")
        .expect("router spec");
    assert_eq!(
        specs[at],
        WeightSpec::Whole("model.layers.0.mlp.gate.weight".to_string())
    );
    let stem = "model.layers.0.mlp.switch_mlp.gate_proj";
    assert_eq!(
        &specs[at + 1..at + 4],
        &[
            WeightSpec::QuantRaw {
                name: format!("{stem}.weight"),
                part: QuantPart::Packed,
            },
            WeightSpec::QuantRaw {
                name: format!("{stem}.scales"),
                part: QuantPart::Scales,
            },
            WeightSpec::QuantRaw {
                name: format!("{stem}.biases"),
                part: QuantPart::Biases,
            },
        ]
    );
    let gate = specs
        .iter()
        .position(|s| s.tensor_name() == "model.layers.0.mlp.shared_expert_gate.weight")
        .expect("shared expert gate spec");
    assert!(matches!(specs[gate], WeightSpec::Whole(_)));
    let shared_down = "model.layers.0.mlp.shared_expert.down_proj.biases";
    assert_eq!(
        specs[gate - 1],
        WeightSpec::QuantRaw {
            name: shared_down.to_string(),
            part: QuantPart::Biases,
        }
    );
}

/// No graph carries a scatter (CUDA rejects `iree_linalg_ext.scatter`). The
/// decode graphs gather the selected experts and never slice the whole bank; the
/// prefill graphs slice the bank and never gather it.
#[test]
fn decode_gathers_selected_experts_and_prefill_slices_the_bank() {
    for json in [QWEN2_PACKED, NEMOTRON_PACKED] {
        let c = config(json, true);
        let n_proj = packed_projections(&c);
        let shared = usize::from(c.moe.as_ref().expect("MoE").shared.is_some());
        let routed = n_proj / (1 + shared);
        for g in graphs(&c) {
            assert!(!g.contains("scatter"), "no scatter in a packed graph");
        }
        let decode = emit_decode(&c, true);
        let ragged = emit_decode_ragged(&c, 4, false).expect("ragged decode emits");
        for g in [&decode, &ragged] {
            assert!(
                g.matches("\"stablehlo.gather\"").count() >= 3 * routed,
                "each routed projection gathers its packed, scales and biases rows"
            );
            assert!(
                g.contains("xui32>, tensor<"),
                "the gathered operand is the packed bank"
            );
        }
        let prefill = emit_prefill(&c, true);
        let bank_gathers = prefill
            .lines()
            .filter(|l| l.contains("\"stablehlo.gather\"") && l.contains("xui32>"))
            .count();
        assert_eq!(bank_gathers, 0, "prefill never gathers the bank");
    }
}

/// An explicit prefill chunk splits the masked-dense combine into
/// `ceil(E / chunk)` dequantized slices per routed projection.
#[test]
fn prefill_chunk_splits_the_bank() {
    let c = config(NEMOTRON_PACKED, true);
    let e = c.moe.as_ref().expect("MoE").n_experts;
    let dequant_slices = |mlir: &str| {
        mlir.lines()
            .filter(|l| l.contains("stablehlo.slice") && l.contains("xui32>"))
            .count()
    };
    let whole = emit_moe_probe_dispatch(
        &c,
        6,
        Precision::F32,
        MoeDispatch::Prefill { chunk: Some(e) },
    );
    let three = emit_moe_probe_dispatch(
        &c,
        6,
        Precision::F32,
        MoeDispatch::Prefill { chunk: Some(3) },
    );
    // relu2: fc1 and fc2, one slice each per chunk.
    assert_eq!(dequant_slices(&whole), 2);
    assert_eq!(dequant_slices(&three), 2 * e.div_ceil(3));
    let decode = emit_moe_probe_dispatch(&c, 6, Precision::F32, MoeDispatch::Decode);
    assert_eq!(dequant_slices(&decode), 0);
    assert!(!decode.contains("scatter") && !three.contains("scatter"));
}

/// The chunk budget, its bounds, and the override.
#[test]
fn prefill_chunk_budget() {
    let moe = |experts: usize, intermediate: usize, act: ExpertAct| MoeConfig {
        n_experts: experts,
        top_k: 6,
        intermediate,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Softmax,
        expert_act: act,
        shared: None,
        first_k_dense: 0,
        layer_mask: None,
        weight_prefix: "mixer",
        names: crate::emitter::moe_families::MoeTensorNames::SWITCH_MLP,
        expert_bias: false,
        parallel_dense: false,
    };
    // Nemotron-3-Nano-30B-A3B: 128 relu2 experts, I = 1856, H = 2688, lp = 256.
    let nano = moe(128, 1856, ExpertAct::Relu2);
    let per_expert = 4 * (2 * 1856 * 2688 + 256 * (1856 + 2688));
    let chunk = prefill_chunk_experts(&nano, 256, 2688, None);
    assert_eq!(chunk, PREFILL_CHUNK_BYTES / per_expert);
    assert!((1..128).contains(&chunk));
    // A tiny bank fits one chunk; a huge expert still gets one per chunk.
    assert_eq!(
        prefill_chunk_experts(&moe(4, 64, ExpertAct::SwiGlu), 8, 64, None),
        4
    );
    assert_eq!(
        prefill_chunk_experts(&moe(4, 1 << 20, ExpertAct::SwiGlu), 8, 1 << 10, None),
        1
    );
    // The override wins, clamped to the bank; junk or zero falls back.
    assert_eq!(prefill_chunk_experts(&nano, 256, 2688, Some("16")), 16);
    assert_eq!(prefill_chunk_experts(&nano, 256, 2688, Some("999")), 128);
    assert_eq!(prefill_chunk_experts(&nano, 256, 2688, Some("0")), chunk);
    assert_eq!(prefill_chunk_experts(&nano, 256, 2688, Some("x")), chunk);
}

/// A size that overflows takes one expert per chunk instead of wrapping into
/// the whole bank, and an input-scaling router budgets its per-expert scaled
/// input `[N, H]` (issue #4244).
#[test]
fn prefill_chunk_budget_is_checked_and_counts_the_scaled_input() {
    let mut huge = config(QWEN2_PACKED, true).moe.expect("MoE config");
    huge.n_experts = 128;
    huge.intermediate = usize::MAX / 4;
    assert_eq!(prefill_chunk_experts(&huge, 256, 2048, None), 1);
    huge.intermediate = 64;
    assert_eq!(prefill_chunk_experts(&huge, usize::MAX / 2, 2048, None), 1);

    let llama4 = include_str!("../../assets/llama4-tiny/config.json");
    let mut scaled = config(llama4, true).moe.expect("MoE config");
    assert!(scaled.scoring.scales_input());
    // A small expert under a long prefill, where the activations dominate.
    (scaled.n_experts, scaled.intermediate) = (1 << 12, 64);
    let mut plain = scaled.clone();
    plain.scoring = MoeScoring::Softmax;
    let (n, h) = (4096, 1024);
    let bytes = |rows: usize| 4 * (3 * 64 * h + n * (2 * 64 + rows * h));
    assert_eq!(
        prefill_chunk_experts(&plain, n, h, None),
        (PREFILL_CHUNK_BYTES / bytes(1)).max(1)
    );
    assert_eq!(
        prefill_chunk_experts(&scaled, n, h, None),
        (PREFILL_CHUNK_BYTES / bytes(2)).max(1)
    );
    assert!(prefill_chunk_experts(&scaled, n, h, None) < prefill_chunk_experts(&plain, n, h, None));
}

/// The env switch: on by default off Metal, `dequant` turns it off, and Metal
/// never packs the bank (its HAL faults on the packed dequant, issue #613).
#[test]
fn packed_experts_env_switch() {
    assert_eq!(PACKED_EXPERTS_ENV, "MLXCEL_XLA_QUANT_EXPERTS");
    for device in ["cuda", "hip", "local-task", "local-sync"] {
        assert!(packed_experts_with_override(device, None));
        assert!(packed_experts_with_override(device, Some("packed")));
        assert!(!packed_experts_with_override(device, Some(" dequant ")));
        assert!(packed_experts_with_override(device, Some("bogus")));
    }
    assert!(!packed_experts_with_override("metal", None));
    assert!(!packed_experts_with_override("metal", Some("packed")));
}
