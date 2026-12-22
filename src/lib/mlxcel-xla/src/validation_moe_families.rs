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

//! Byte-exact fixtures for the MoE family readers of issue #4196: one
//! synthetic tiny config per family, with the four MoE golden graphs
//! (argmax-token and raw-logits prefill, argmax decode, ragged logits decode).
//! The routing kinds are proven against an HF fp32 oracle on real (or
//! layer-truncated) checkpoints by `scripts/xla/validate_arch.sh`; these guard
//! the composed emit.

use super::{ArchFixture, GraphFixture, GraphKind};

/// The four MoE golden graphs for `assets/<arch>/`, as in `olmoe-tiny`.
macro_rules! moe_family_fixture {
    ($ident:ident, $arch:literal) => {
        pub(crate) static $ident: ArchFixture = ArchFixture {
            arch: $arch,
            config_json: include_str!(concat!("../assets/", $arch, "/config.json")),
            packed_experts: false,
            graphs: &[
                GraphFixture {
                    kind: GraphKind::Prefill { sample: true },
                    golden_name: "prefill.mlir",
                    golden: include_str!(concat!("../assets/", $arch, "/prefill.mlir")),
                },
                GraphFixture {
                    kind: GraphKind::Decode { sample: true },
                    golden_name: "decode.mlir",
                    golden: include_str!(concat!("../assets/", $arch, "/decode.mlir")),
                },
                GraphFixture {
                    kind: GraphKind::Prefill { sample: false },
                    golden_name: "prefill_logits.mlir",
                    golden: include_str!(concat!("../assets/", $arch, "/prefill_logits.mlir")),
                },
                GraphFixture {
                    kind: GraphKind::DecodeRagged {
                        b_max: 4,
                        sample: false,
                    },
                    golden_name: "decode_ragged_logits_b4.mlir",
                    golden: include_str!(concat!(
                        "../assets/",
                        $arch,
                        "/decode_ragged_logits_b4.mlir"
                    )),
                },
            ],
        };
    };
}

// GLM-4.5: q/k/v bias, partial RoPE, a leading dense layer, grouped sigmoid
// routing with a correction bias and an ungated shared expert.
moe_family_fixture!(GLM4_MOE_TINY, "glm4-moe-tiny");
// dots.llm1: per-head q/k norm, the `experts` bank, sigmoid routing with a
// routed scaling factor and two shared experts.
moe_family_fixture!(DOTS1_TINY, "dots1-tiny");
// ERNIE-4.5-MoE: interleaved RoPE, a leading dense layer, the corrected
// softmax router (`[1, E]` bias) and shared experts.
moe_family_fixture!(ERNIE4_5_MOE_TINY, "ernie4-5-moe-tiny");
// GraniteMoE: the Granite multipliers and a renormalized softmax top-k over
// the split fused gate/up bank.
moe_family_fixture!(GRANITEMOE_TINY, "granitemoe-tiny");
// Qwen3.5-MoE: the VLM wrapper over the GatedDeltaNet / gated attention text
// hybrid with a gated shared expert.
moe_family_fixture!(QWEN3_5_MOE_TINY, "qwen3-5-moe-tiny");
// gpt-oss (#4198): attention sinks on an alternating sliding / full
// schedule, YaRN, q/k/v and o_proj biases, and the clamped SwiGLU experts
// with router and expert biases.
moe_family_fixture!(GPT_OSS_TINY, "gpt-oss-tiny");
// Llama 4 (#4201): chunked attention on the RoPE layers and a NoPE
// full-attention layer with temperature tuning, the weightless q/k L2 norm,
// interleaved llama3 RoPE, a dense layer (`interleave_moe_layer_step = 2`)
// and top-1 sigmoid routing that scales the expert input, beside an ungated
// shared expert.
moe_family_fixture!(LLAMA4_TINY, "llama4-tiny");

// DeepSeek-V3 (issue #4197): MLA attention (q LoRA, YaRN with the mscale
// softmax correction, interleaved RoPE) on every layer, a leading dense
// layer, then grouped sigmoid routing with a correction bias and a shared
// expert. Too large to prove on a real checkpoint here; its family readers
// share the MLA and routing primitives GLM-4.7-Flash proves.
moe_family_fixture!(DEEPSEEK_V3_TINY, "deepseek-v3-tiny");

/// Gemma 4 26B-A4B (issue #4233): the per-layer attention table (one sliding
/// and one full K=V layer) with the parallel dense + routed GeGLU FFN, routed
/// by the scaled-input top-k-then-softmax router over a packed affine bank
/// (`packed_experts`, the dispatch the real checkpoint needs).
pub(crate) static GEMMA4_MOE_TINY: ArchFixture = ArchFixture {
    arch: "gemma4-moe-tiny",
    config_json: include_str!("../assets/gemma4-moe-tiny/config.json"),
    packed_experts: true,
    graphs: &[
        GraphFixture {
            kind: GraphKind::Decode { sample: true },
            golden_name: "decode.mlir",
            golden: include_str!("../assets/gemma4-moe-tiny/decode.mlir"),
        },
        GraphFixture {
            kind: GraphKind::Prefill { sample: true },
            golden_name: "prefill.mlir",
            golden: include_str!("../assets/gemma4-moe-tiny/prefill.mlir"),
        },
    ],
};

/// The MLA family fixtures (issue #4197), frozen by `freeze_mla_family_goldens`.
#[cfg(test)]
pub(crate) static MLA_FAMILY_FIXTURES: [&ArchFixture; 1] = [&DEEPSEEK_V3_TINY];

/// The family fixtures, in the order [`super::REGISTERED`] lists them.
#[cfg(test)]
pub(crate) static MOE_FAMILY_FIXTURES: [&ArchFixture; 8] = [
    &GLM4_MOE_TINY,
    &DOTS1_TINY,
    &ERNIE4_5_MOE_TINY,
    &GRANITEMOE_TINY,
    &QWEN3_5_MOE_TINY,
    &GPT_OSS_TINY,
    &LLAMA4_TINY,
    &GEMMA4_MOE_TINY,
];
