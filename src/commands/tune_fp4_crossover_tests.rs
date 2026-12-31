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

use super::*;
use clap::Parser;
use mlxcel_core::autotune::{Measurement, ProfileConfig, Tactic, select};

#[derive(Parser, Debug)]
struct Cli {
    #[command(flatten)]
    tune: TuneArgs,
}

fn shape() -> Fp4ProbeShape {
    Fp4ProbeShape {
        format: Fp4Format::MxFp4,
        operation: Fp4Operation::RoutedMoe,
        n: 2880,
        k: 2880,
        experts: 32,
        top_k: 4,
    }
}

#[test]
fn fp4_crossover_is_explicit_and_separate_from_tactic_storage() {
    let a = Cli::try_parse_from(["tune", "--kernels", "--include-numeric"]).unwrap();
    assert!(!a.tune.fp4_crossover);
    let a = Cli::try_parse_from(["tune", "--kernels", "--fp4-crossover", "-m", "model"]).unwrap();
    assert!(a.tune.fp4_crossover);
    assert!(Cli::try_parse_from(["tune", "--fp4-crossover"]).is_err());
    for arg in ["--precision", "--rocm-qmm", "--serving", "--show-profile"] {
        assert!(Cli::try_parse_from(["tune", "--kernels", "--fp4-crossover", arg]).is_err());
    }
}

#[test]
fn fp4_crossover_checks_geometry_and_keeps_exact_batches() {
    let s = shape();
    assert!(in_bounds(s, 512));
    assert!(!in_bounds(s, 0));
    assert!(!in_bounds(s, 65536));
    assert!(!in_bounds(Fp4ProbeShape { top_k: 33, ..s }, 1));
    assert!(!in_bounds(Fp4ProbeShape { k: 2896, ..s }, 1));
    assert!(!in_bounds(Fp4ProbeShape { n: u32::MAX, ..s }, 1));
    assert!(!in_bounds(
        Fp4ProbeShape {
            n: 65536,
            k: 65536,
            ..s
        },
        1
    ));
    assert!(matrix(&[s], u32::MAX, 1).is_err());
    let m = matrix(&[s], 3, 511).unwrap();
    assert!(m.iter().all(|c| c.batch <= 3));
    assert!(
        m.iter()
            .any(|c| c.rows == 3 && c.phase == InferencePhase::Decode)
    );
    assert!(
        m.iter()
            .any(|c| c.rows == 256 && c.phase == InferencePhase::ChunkedPrefill)
    );
    assert!(
        m.iter()
            .any(|c| c.rows == 12 && c.phase == InferencePhase::SpeculativeVerify)
    );
    assert!(
        m.iter()
            .any(|c| c.rows == 513 && c.phase == InferencePhase::MixedBatch)
    );
}

#[test]
fn fp4_crossover_replays_loads_with_unique_experts_per_token() {
    let m = matrix(&[shape()], 1, 512).unwrap();
    assert_eq!(histogram(&m[0]), vec![64; 32]);
    let skew = histogram(&m[1]);
    assert_eq!(skew.iter().sum::<u32>(), 2048);
    assert!(skew[0] >= 448);
    for ids in route_ids(&m[1]).chunks_exact(4) {
        assert_eq!(
            ids.iter().collect::<std::collections::BTreeSet<_>>().len(),
            4
        );
    }
}

#[test]
fn fp4_crossover_requires_both_actual_kernels_and_no_fallback() {
    let w = |a, b| Witness {
        arms: [a, b].map(|mask| Arm {
            mask,
            ..Arm::default()
        }),
    };
    let base = 1u64 << (32 + 17);
    let grouped = 1u64 << (32 + 19);
    assert!(confirmed(shape(), w(base, grouped)));
    for bad in [0, base, grouped | base, 1 << 14, 1u64 << (32 + 18)] {
        assert!(!confirmed(shape(), w(base, bad)));
    }
    assert!(!confirmed(shape(), w(0, grouped)));
    let nv = Fp4ProbeShape {
        format: Fp4Format::NvFp4,
        ..shape()
    };
    assert!(confirmed(nv, w(1 << 10, 1 << 14)));
    assert!(!confirmed(nv, w(1 << 10, 1 << 3)));
    let dense = Fp4ProbeShape {
        operation: Fp4Operation::Dense,
        experts: 0,
        top_k: 0,
        ..nv
    };
    assert!(confirmed(dense, w(1 << 6, 1 << 3)));
}

#[test]
fn fp4_crossover_holes_and_nonmonotonic_wins_never_extrapolate() {
    let c = matrix(&[shape()], 1, 512).unwrap()[0];
    let cell = |rows| Cell {
        rows,
        phase: InferencePhase::Decode,
        ..c
    };
    let results = [
        (cell(1), true),
        (cell(2), false),
        (cell(4), true),
        (cell(16), true),
        (
            Cell {
                load: Load::Skewed,
                ..cell(16)
            },
            false,
        ),
    ];
    let picks = candidates(&results).unwrap();
    assert_eq!(picks.len(), 1);
    assert_eq!(picks[0].phases().decode, Fp4Mode::W4a4);
    assert_eq!(picks[0].phases().prefill, Fp4Mode::W4a16);
    assert!(picks[0].w4a4_rows().dense.is_empty());
    assert_eq!(
        picks[0].w4a4_rows().routed_moe,
        vec![
            RowRange {
                min: 1,
                max: Some(1)
            },
            RowRange {
                min: 4,
                max: Some(4)
            }
        ]
    );
    assert!(candidates(&[(cell(1), false)]).unwrap().is_empty());
}

#[test]
fn fp4_crossover_ties_and_noisy_wins_keep_the_control() {
    let default = Tactic::new("w4a16", vec![0]);
    for samples in [vec![100.; 5], vec![99.; 5], vec![80., 90., 95., 105., 110.]] {
        let measurements = [
            Measurement::from_samples(default.clone(), vec![100.; 5]).unwrap(),
            Measurement::from_samples(Tactic::new("w4a4", vec![1]), samples).unwrap(),
        ];
        let (choice, _) = select(&measurements, &default, &ProfileConfig::default());
        assert_eq!(choice.index, 0);
    }
}

#[test]
fn fp4_crossover_collects_only_the_measured_dispatch_in_its_phase() {
    let cells = matrix(&[shape()], 1, 512).unwrap();
    let event = json!({"mlxcel_fp4_trace":1,"stage":"execution","format":"mxfp4","phase":"prefill",
        "op":"routed_moe","effective_mode":"w4a4","kernel":"mxfp4_cutlass_grouped_gemm"});
    let mut wrong = event.clone();
    wrong["phase"] = json!("decode");
    let log =
        format!("{event}\nfp4_crossover_begin 0 1\n{event}\n{wrong}\nfp4_crossover_end\n{event}\n");
    let names = kernel_names(log.as_bytes(), &cells).unwrap();
    assert!(names[0][0].is_empty());
    assert_eq!(names[0][1], ["mxfp4_cutlass_grouped_gemm"]);
    assert!(kernel_names(b"fp4_crossover_begin 0 0\n", &cells).is_err());
    assert!(kernel_names(b"fp4_crossover_begin 1000 0\n", &cells).is_err());
}
