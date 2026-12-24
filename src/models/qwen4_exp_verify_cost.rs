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

//! Whether a Qwen4-Exp MTP verify block is known to cost more than classic
//! decode on this backend (issue #4336).
//!
//! Off Metal the verify forward keeps decode's bytes by running the QSA
//! attention one query at a time, the GatedDeltaNet recurrence as single
//! steps and the routed experts row by row, and reads the dense projections
//! and the LM head once per block through `mlxcel_core::gemv_rows` on CUDA.
//! Measured on GB10 (sm_121) with `nvidia/Qwen4-35B-A3B-NVFP4`, whose routed
//! experts are NVFP4 and every other projection dense bf16, a 4-row verify
//! still costs about 1.8 classic steps, and MTP at block 4 decodes at about
//! 0.91x classic decode at an acceptance of 0.62 (`docs/supported-models.md`).
//! The server's adaptive MTP policy declines such a pairing without profiling
//! it and the offline CLI warns; `MLXCEL_ENABLE_MTP_B1=1` still forces the
//! burst.
//!
//! The key is that measured layout: dense non-expert projections and routed
//! experts at 4 bits or fewer. The vendor FP8 build (experts requantized to
//! `mxfp8`, 8 bits) and the bf16 build (dense experts) have dense non-expert
//! projections too, but their throughput was not measured, and wider experts
//! change the balance (the NVFP4 experts' verify time barely grows with the
//! width, so a wider classic step could favor MTP), so they keep the adaptive
//! profiling.

use mlxcel_core::layers::UnifiedLinear;

use super::{DecoderLayer, Mixer, Qwen4ExpModel};

/// The widest routed-expert bit width of the measured layout (NVFP4).
const MEASURED_EXPERT_BITS: i32 = 4;

impl DecoderLayer {
    /// Whether the mixer's input projection is a dense (unquantized) matrix,
    /// as in the ModelOpt NVFP4 pack, which quantizes only the routed experts.
    ///
    /// Used by: [`Qwen4ExpModel::non_expert_projections_dense`].
    fn mixer_projection_is_dense(&self) -> bool {
        let projection = match &self.mixer {
            Mixer::Linear(delta_net) => delta_net.input_projection(),
            Mixer::Attention(attention) => attention.query_projection(),
        };
        matches!(projection, UnifiedLinear::Regular(_))
    }

    /// Whether the routed experts are quantized at 4 bits or fewer, as the
    /// ModelOpt NVFP4 pack's are.
    ///
    /// Used by: [`Qwen4ExpModel::mtp_verify_slower_than_decode`].
    fn routed_experts_at_most_4_bits(&self) -> bool {
        self.mlp
            .routed_expert_bits()
            .is_some_and(|bits| bits <= MEASURED_EXPERT_BITS)
    }
}

impl Qwen4ExpModel {
    /// Whether every layer's mixer reads its input through a dense matrix:
    /// the layout of the ModelOpt NVFP4 pack (`nvidia/Qwen4-35B-A3B-NVFP4`,
    /// routed experts NVFP4 and every other projection bf16), of the vendor
    /// FP8 build (routed experts FP8, the rest bf16) and of an unquantized
    /// checkpoint.
    ///
    /// Used by: [`Self::mtp_verify_slower_than_decode`].
    pub fn non_expert_projections_dense(&self) -> bool {
        !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(DecoderLayer::mixer_projection_is_dense)
    }

    /// Why an MTP verify block on this target is known to cost more than the
    /// tokens it yields over classic decode, or `None` when it is not known
    /// to: off Apple Silicon, with dense non-expert projections and routed
    /// experts at 4 bits or fewer in every layer (see the module
    /// documentation for what was measured and what was not).
    ///
    /// Used by: `mtp_policy::mtp_verify_slower_than_decode` (the server's
    /// B = 1 gate), [`mtp_slower_than_decode_warning`] (the offline
    /// `run_offline_mtp` warning).
    pub fn mtp_verify_slower_than_decode(&self) -> Option<&'static str> {
        (!mlxcel_core::metal_is_available()
            && self.non_expert_projections_dense()
            && self
                .layers
                .iter()
                .all(DecoderLayer::routed_experts_at_most_4_bits))
        .then_some(
            "off Apple Silicon a Qwen4-Exp verify block with dense non-expert projections and \
             4-bit routed experts (the ModelOpt NVFP4 pack) costs more than the tokens it adds \
             over classic decode (measured on GB10, issue #4336)",
        )
    }
}

/// The warning offline `mlxcel generate --draft-model` prints for a target
/// whose MTP verify block is known to cost more than the tokens it adds
/// ([`Qwen4ExpModel::mtp_verify_slower_than_decode`]), or `None`. Drafting
/// still runs and, once the exactness probe has passed, stays byte-identical
/// to classic decode at temperature 0; the warning only says that it is
/// slower here.
///
/// Used by: `run_offline_mtp` (`src/commands/generate.rs`).
pub fn mtp_slower_than_decode_warning(model: &Qwen4ExpModel) -> Option<String> {
    model.mtp_verify_slower_than_decode().map(|reason| {
        format!(
            "Warning: MTP speculative decoding on this Qwen4-Exp target is expected to be \
             slower than classic decode: {reason}. With the exactness probe passed, output \
             stays byte-identical to classic decode at temperature 0. Drop --draft-model for \
             faster decoding; mlxcel-server declines this pairing unless \
             MLXCEL_ENABLE_MTP_B1=1."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::super::parity_tests::{
        fixture, quantized_tiny_model, routed_expert_quantized_tiny_model, tiny_model,
    };
    use super::mtp_slower_than_decode_warning;

    /// Only the measured layout, dense non-expert projections with routed
    /// experts at 4 bits (the ModelOpt NVFP4 pack), is known to verify slower
    /// than classic decode off Metal, which is what the server's adaptive
    /// policy declines and the offline CLI warns about. Quantized non-expert
    /// projections (`oQ4e-mtp`, the mlx-lm conversions), 8-bit experts (the
    /// vendor FP8 build) and dense experts (the bf16 build) are not; on Metal
    /// nothing is.
    #[test]
    fn only_the_measured_nvfp4_layout_marks_a_slower_verify_off_metal() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let fixture = fixture("model");
        let nvfp4_layout = routed_expert_quantized_tiny_model(&fixture, 4);
        let fp8_layout = routed_expert_quantized_tiny_model(&fixture, 8);
        let dense = tiny_model(&fixture);
        let quantized = quantized_tiny_model(&fixture);
        for (label, model) in [
            ("nvfp4 layout", &nvfp4_layout),
            ("fp8 layout", &fp8_layout),
            ("dense", &dense),
        ] {
            assert!(model.non_expert_projections_dense(), "{label}");
        }
        assert!(!quantized.non_expert_projections_dense());
        for (label, model) in [
            ("fp8 layout", &fp8_layout),
            ("dense", &dense),
            ("quantized", &quantized),
        ] {
            assert!(model.mtp_verify_slower_than_decode().is_none(), "{label}");
            assert!(mtp_slower_than_decode_warning(model).is_none(), "{label}");
        }
        if mlxcel_core::metal_is_available() {
            assert!(nvfp4_layout.mtp_verify_slower_than_decode().is_none());
            assert!(mtp_slower_than_decode_warning(&nvfp4_layout).is_none());
            return;
        }
        let reason = nvfp4_layout
            .mtp_verify_slower_than_decode()
            .expect("off Metal the measured layout is known to verify slower");
        let warning = mtp_slower_than_decode_warning(&nvfp4_layout).expect("the CLI warns");
        assert!(warning.starts_with("Warning: "), "{warning}");
        assert!(warning.contains(reason), "{warning}");
        assert!(warning.contains("byte-identical"), "{warning}");
        assert!(warning.contains("MLXCEL_ENABLE_MTP_B1=1"), "{warning}");
    }
}
