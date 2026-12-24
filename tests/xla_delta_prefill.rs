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

//! Run with the pinned IREE distribution and `MLXCEL_XLA_DEVICE=metal`.
//! `cargo test --features xla-iree --test xla_delta_prefill -- --ignored`.
#![cfg(feature = "xla-iree")]

use mlxcel_xla::{DeltaProbeInputs, DeltaProbeSpec, run_delta_probe};

// Capacity 256 used to fail Metal lowering for the scalar gate. Poison
// every padded row so replacing the select with multiplication also fails.
#[test]
#[ignore = "requires IREE compiler and runtime (MLXCEL_XLA_DEVICE, default metal)"]
fn delta_prefill_clears_nan_padding() {
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "metal".into());
    for gate in ["scalar", "per_channel"] {
        let spec = DeltaProbeSpec {
            rows: 256,
            gate: gate.into(),
            ..DeltaProbeSpec::default()
        };
        let padded = |width: usize, value: f32| {
            let mut data = vec![f32::NAN; spec.rows * width];
            data[..width].fill(value);
            data
        };
        let heads = spec.n_v_heads;
        let keys = heads * spec.head_k_dim;
        let values = heads * spec.head_v_dim;
        let inputs = DeltaProbeInputs {
            q: padded(keys, 1.0),
            k: padded(keys, 1.0),
            v: padded(values, 2.0),
            g: padded(if gate == "scalar" { heads } else { keys }, 0.0),
            beta: padded(heads, 0.5),
            real_len: 1,
            s0: vec![0.0; keys * spec.head_v_dim],
        };
        let result = run_delta_probe(&device, &spec, &inputs).expect("run delta prefill");
        // beta * v = 1, so each state entry is a normalized key component.
        // The scaled query reads back the same value up to the norm epsilon.
        let expected = 1.0 / (spec.head_k_dim as f32).sqrt();
        for &x in result.s.iter().chain(&result.o[..values]) {
            assert!((x - expected).abs() < 5e-5, "{gate}: {x} vs {expected}");
        }
        assert!(result.o[values..].iter().all(|&x| x == 0.0), "{gate}");
    }
}
