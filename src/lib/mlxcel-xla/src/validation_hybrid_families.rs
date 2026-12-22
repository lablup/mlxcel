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

//! Byte-exact fixtures for the short-conv and Mamba2 hybrids of issue #4200:
//! one synthetic tiny config per family, with the four golden graphs
//! (argmax-token and raw-logits prefill, argmax decode, ragged logits decode).
//! The real checkpoints are proven token-exact by `scripts/xla/validate_arch.sh`;
//! these guard the composed emit.

use super::{ArchFixture, GraphFixture, GraphKind};

/// The four golden graphs for `assets/<arch>/`, as in `lfm2-tiny`.
macro_rules! hybrid_family_fixture {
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

// LFM2: short-conv and attention layers (per-head q/k norm, plain RoPE) with
// the auto-adjusted SwiGLU width.
hybrid_family_fixture!(LFM2_TINY, "lfm2-tiny");
// LFM2-MoE: a leading dense layer, then sigmoid routing with the expert bias
// steering the top-k only and renormalized weights.
hybrid_family_fixture!(LFM2_MOE_TINY, "lfm2-moe-tiny");
// GraniteMoeHybrid: Mamba2 and NoPE attention layers, each followed by the
// softmax-routed bank and the fused `shared_mlp`, with the Granite multipliers.
hybrid_family_fixture!(GRANITEMOEHYBRID_TINY, "granitemoehybrid-tiny");

/// The family fixtures, in the order [`super::REGISTERED`] lists them.
#[cfg(test)]
pub(crate) static HYBRID_FAMILY_FIXTURES: [&ArchFixture; 3] =
    [&LFM2_TINY, &LFM2_MOE_TINY, &GRANITEMOEHYBRID_TINY];
