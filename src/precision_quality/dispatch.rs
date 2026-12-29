// Copyright 2026 Lablup Inc.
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

//! Per-forward witnesses from the CUDA dispatch sites in fp4_trace.h.
//! Mixed launches are normal, e.g. guarded attention plus fused experts.

use super::*;
use mlxcel_core::fp4_policy::Fp4Operation::{Dense, GatedMlp, RoutedMoe};

// Indices are the CUDA Site bit numbers, before the MXFP4 shift. Some
// sites cover multiple backends, so name the site rather than guessing.
const SITES: [&str; 20] = [
    "nvfp4_cutlass_block_scaled_gemm",
    "nvfp4_cublaslt_block_scaled_gemm",
    "nvfp4_fp_qmv_tc",
    "nvfp4_block_scaled_prefill",
    "nvfp4_dequant_cublas_gemm",
    "qmm_sm90",
    "qmm_sm80",
    "qmm_naive",
    "qmv",
    "dequant_grouped_gemm",
    "gather_qmm_rhs_sm80",
    "gather_qmm_sm80",
    "gather_qmm_naive",
    "gather_qmv",
    "fused_moe_nvfp4",
    "nvfp4_static_gelu_mlp",
    "fp_qmv",
    "fp_gather_qmv",
    "mxfp4_cutlass_block_scaled_gemm",
    "mxfp4_cutlass_grouped_gemm",
];

pub(super) fn observe(
    blocks: &[Block],
    candidate: &PrecisionCandidate,
) -> (Vec<DispatchRecord>, Option<Rejection>) {
    let mut records = Vec::new();
    let mut failure = None;
    let mut exercised = false;
    for b in blocks {
        let mask = if candidate.format() == Fp4Format::MxFp4 {
            b.mask >> 32
        } else {
            b.mask & u64::from(u32::MAX)
        };
        let mut expected = false;
        let mut reached = false;
        let mut unexpected = mask == 0 || mask >> SITES.len() != 0;
        let start = records.len();
        for (i, site) in SITES.iter().enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            let operation = match i {
                9..=14 | 17 | 19 => RoutedMoe,
                15 => GatedMlp,
                _ => Dense,
            };
            let allowed = candidate.phases().mode(b.phase) == Fp4Mode::W4a4
                && candidate
                    .w4a4_rows()
                    .ranges(operation)
                    .iter()
                    .any(|range| range.contains(b.width));
            let enabled = matches!(i, 0 | 1 | 3 | 14 | 15 | 18 | 19);
            expected |= allowed;
            reached |= enabled;
            unexpected |= enabled && !allowed;
            records.push(DispatchRecord {
                operation,
                phase: b.phase,
                rows: b.width,
                requested: if allowed {
                    Fp4Mode::W4a4
                } else {
                    Fp4Mode::W4a16
                },
                effective: if enabled {
                    Fp4Mode::W4a4
                } else {
                    Fp4Mode::W4a16
                },
                kernel: (*site).into(),
                fallback_reason: (allowed && !enabled)
                    .then(|| "guarded_or_unavailable".to_string()),
            });
        }
        exercised |= reached;
        if unexpected || expected != reached {
            let detail = format!(
                "{} at {} rows, expected W4A4 {expected}, dispatch mask {mask:#x}",
                b.phase.as_str(),
                b.width
            );
            failure.get_or_insert(Rejection {
                reason: RejectionReason::UnexpectedFallback,
                detail,
            });
        }
        // Repeated decode steps are checked individually but need only
        // one copy of an identical sequence of kernel witnesses.
        let n = records.len() - start;
        if n > 0 && start >= n && records[start - n..start] == records[start..] {
            records.truncate(start);
        }
    }
    if blocks.is_empty() || (!candidate.is_w4a16() && !exercised) {
        failure.get_or_insert(Rejection {
            reason: RejectionReason::InsufficientCoverage,
            detail: "no measured forward exercised the requested precision".into(),
        });
    }
    (records, failure)
}
