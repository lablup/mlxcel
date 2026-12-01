// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Pure-Rust emit checks for the gated delta-rule primitive (issue #3352). The
//! numeric gate against HF is `spike/openxla/delta_oracle.py` with
//! `examples/xla_ssm_probe.rs --kernel delta`.

use super::builder::Precision;
use super::delta::{DELTA_DEFAULT_CHUNK, DeltaConfig, DeltaGate};
use super::model::{ProbeMode, emit_delta_probe, emit_delta_probe_with};

fn count(graph: &str, needle: &str) -> usize {
    graph.matches(needle).count()
}

fn assert_lowerable(graph: &str) {
    for banned in [
        "scatter",
        "stablehlo.while",
        "stablehlo.custom_call",
        "reduce_window",
    ] {
        assert!(
            !graph.contains(banned),
            "delta probe must not emit {banned}"
        );
    }
}

#[test]
fn delta_config_validates_the_head_repeat_and_limits() {
    for gate in [DeltaGate::Scalar, DeltaGate::PerChannel] {
        DeltaConfig::tiny(gate)
            .validate()
            .expect("tiny config is valid");
    }
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.n_v_heads = 3; // not a multiple of Hk = 2
    assert!(bad.validate().unwrap_err().contains("multiple"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.n_v_heads = 1;
    assert!(bad.validate().unwrap_err().contains("multiple"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.head_k_dim = 0;
    assert!(bad.validate().unwrap_err().contains("positive"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.chunk = 0;
    assert!(bad.validate().unwrap_err().contains("chunk"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.chunk = 257;
    assert!(bad.validate().unwrap_err().contains("exceeds"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.conv_kernel = 1;
    assert!(bad.validate().unwrap_err().contains("conv_kernel"));
    let mut bad = DeltaConfig::tiny(DeltaGate::Scalar);
    bad.head_v_dim = usize::MAX / 4 + 1;
    bad.n_v_heads = 4;
    bad.head_k_dim = 8;
    assert!(bad.validate().unwrap_err().contains("overflow"));
}

#[test]
fn delta_probe_emits_both_modes_and_both_gate_shapes() {
    for gate in [DeltaGate::Scalar, DeltaGate::PerChannel] {
        let c = DeltaConfig::tiny(gate);
        for mode in [ProbeMode::Decode, ProbeMode::Prefill] {
            let graph = emit_delta_probe(&c, 8, mode);
            assert_lowerable(&graph);
            assert!(graph.contains("module @delta_probe"), "{}", gate.name());
            // Gate shape: [8,Hv] scalar, [8,Hv,Dk] per channel.
            let gate_ty = match gate {
                DeltaGate::Scalar => "tensor<8x4xf32>",
                DeltaGate::PerChannel => "tensor<8x4x8xf32>",
            };
            assert!(
                graph.contains(gate_ty),
                "missing {gate_ty} in {}",
                gate.name()
            );
            // State is [B,Hv,Dk,Dv] on decode and [Hv,Dk,Dv] on prefill.
            let state_ty = match mode {
                ProbeMode::Decode => "tensor<8x4x8x8xf32>",
                ProbeMode::Prefill => "tensor<4x8x8xf32>",
            };
            assert!(graph.contains(state_ty), "missing {state_ty}");
        }
    }
}

#[test]
fn delta_probe_l2norm_is_optional() {
    let mut c = DeltaConfig::tiny(DeltaGate::Scalar);
    c.use_qk_l2norm = true;
    assert!(emit_delta_probe(&c, 4, ProbeMode::Decode).contains("stablehlo.rsqrt"));
    c.use_qk_l2norm = false;
    assert!(!emit_delta_probe(&c, 4, ProbeMode::Decode).contains("stablehlo.rsqrt"));
}

/// The intra-chunk forward substitution is a fixed `chunk`-step unroll, so the
/// only contraction growth with capacity is the sequential inter-chunk scan
/// (4 dot_generals per chunk). A per-row unroll would grow far faster.
#[test]
fn delta_prefill_graph_grows_by_the_inter_chunk_scan_only() {
    for gate in [DeltaGate::Scalar, DeltaGate::PerChannel] {
        let c = DeltaConfig::tiny(gate);
        let one = emit_delta_probe(&c, DELTA_DEFAULT_CHUNK, ProbeMode::Prefill);
        let two = emit_delta_probe(&c, 2 * DELTA_DEFAULT_CHUNK, ProbeMode::Prefill);
        let three = emit_delta_probe(&c, 3 * DELTA_DEFAULT_CHUNK, ProbeMode::Prefill);
        let dots = |graph: &str| count(graph, "stablehlo.dot_general");
        assert_eq!(dots(&two) - dots(&one), 4, "{}", gate.name());
        assert_eq!(dots(&three) - dots(&two), 4, "{}", gate.name());
    }
}

/// `real_len` need not be a chunk multiple: the graph pads to whole chunks and
/// masks the tail rows in-graph, so it emits the same way for any length.
#[test]
fn delta_prefill_pads_a_partial_final_chunk() {
    for gate in [DeltaGate::Scalar, DeltaGate::PerChannel] {
        let c = DeltaConfig::tiny(gate);
        let graph = emit_delta_probe(&c, 130, ProbeMode::Prefill);
        assert_lowerable(&graph);
        // 130 rows pad to 3 chunks of 64 for the batched intra-chunk work.
        assert!(graph.contains("tensor<3x4x64x8xf32>"), "{}", gate.name());
    }
}

#[test]
fn delta_probe_rejects_a_zero_row_or_invalid_config() {
    let mut c = DeltaConfig::tiny(DeltaGate::Scalar);
    c.chunk = 0;
    let result = std::panic::catch_unwind(|| emit_delta_probe(&c, 4, ProbeMode::Decode));
    assert!(result.is_err(), "an invalid config must not emit");
    let c = DeltaConfig::tiny(DeltaGate::Scalar);
    let result = std::panic::catch_unwind(|| emit_delta_probe(&c, 0, ProbeMode::Decode));
    assert!(result.is_err(), "zero rows must not emit");
    // The explicit-precision form is what the runner uses; it must agree with
    // the f32 default.
    assert_eq!(
        emit_delta_probe(&c, 4, ProbeMode::Decode),
        emit_delta_probe_with(&c, 4, ProbeMode::Decode, Precision::F32)
    );
}
