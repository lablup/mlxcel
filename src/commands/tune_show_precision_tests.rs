// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! What `--show-profile` says about a precision entry (issue #4593).

use mlxcel_core::autotune::catalog::{DeviceSignature, ProfileSource};
use mlxcel_core::autotune::precision::{
    BuildIdentity, CheckpointIdentity, LayerRange, PhaseModes, PrecisionCandidate,
    PrecisionIdentity, ProtectedRange, RowRules,
};
use mlxcel_core::fp4_policy::Fp4Format;

use super::*;

#[path = "../../tests/common/precision_fixture.rs"]
mod precision_fixture;

fn candidate(protected: Vec<ProtectedRange>) -> PrecisionCandidate {
    PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::prefill_only(),
        RowRules::uniform(vec![RowRange { min: 2, max: None }]),
        protected,
    )
    .unwrap()
}

fn selection(protected: Vec<ProtectedRange>) -> PrecisionSelection {
    let candidate = candidate(protected);
    let identity = PrecisionIdentity {
        checkpoint: CheckpointIdentity {
            weights_sha256: "1".repeat(64),
            weight_files: 1,
            weight_bytes: 8,
            metadata_sha256: "2".repeat(64),
        },
        adapters: Vec::new(),
        execution: ExecutionIdentity {
            backend: "cuda".into(),
            device: DeviceSignature {
                name: "a device".into(),
                arch: Some("sm_121".into()),
            },
            kv_cache: "fp16".into(),
            settings: Default::default(),
            build: BuildIdentity {
                mlxcel_version: "0.0.0".into(),
                mlx_commit: "abc".into(),
                kernel_sources_sha256: "3".repeat(64),
                cublaslt_version: 0,
                fp4_kernels: Vec::new(),
            },
        },
    };
    PrecisionSelection {
        candidate: candidate.clone(),
        source: ProfileSource::Explicit("entry.json".into()),
        entry: precision_fixture::invented_entry(identity, &candidate),
        findings: Vec::new(),
    }
}

fn outer_layers() -> Vec<ProtectedRange> {
    vec![ProtectedRange {
        projection: None,
        layers: LayerRange { first: 0, last: 3 },
    }]
}

#[test]
fn a_selection_is_explained_by_phase_rows_layers_workload_and_quality() {
    assert_eq!(
        selection_lines(&selection(outer_layers())),
        [
            "  format:    mxfp4",
            "  w4a4:     prefill, chunked_prefill",
            "  w4a16:    decode, speculative_verify, mixed_batch, unknown",
            "  w4a4 rows: dense 2+; gated_mlp 2+; routed_moe 2+",
            "  protected: layers 0-3",
            "  workloads: 512 in / 64 out x 1 (no speed or quality was measured outside them)",
            "  quality:   perplexity +1.01% held out, +1.01% tuning, budget +2.00%",
            "  measured:  2026-01-01, mlxcel 0.0.0, 1 candidates, on a device",
        ]
    );
}
