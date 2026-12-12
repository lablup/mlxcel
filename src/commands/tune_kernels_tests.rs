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
use mlxcel_core::autotune::ops::kernel_tactic_ops::ring_candidates;
use serde_json::json;

#[test]
fn gemma4_has_two_attention_types_a_norm_width_and_value_norms() {
    let cfg = json!({"model_type": "gemma4", "text_config": {
        "hidden_size": 5376, "num_attention_heads": 32, "num_key_value_heads": 16,
        "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 4}});
    let (att, width, v_norm) = kernel_shapes(&cfg).unwrap();
    assert_eq!(
        att,
        vec![
            AttnGeometry {
                hq: 32,
                hkv: 16,
                dim: 256
            },
            AttnGeometry {
                hq: 32,
                hkv: 4,
                dim: 512
            },
        ]
    );
    assert_eq!(width, Some(5376));
    assert!(v_norm);
}

#[test]
fn qwen3_has_one_attention_type_and_no_gemma_norms() {
    let cfg = json!({"model_type": "qwen3", "hidden_size": 2560,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128});
    let (att, width, v_norm) = kernel_shapes(&cfg).unwrap();
    assert_eq!(
        att,
        vec![AttnGeometry {
            hq: 32,
            hkv: 8,
            dim: 128
        }]
    );
    assert_eq!(width, None);
    assert!(!v_norm);
    let bad = json!({"model_type": "x", "hidden_size": 64, "num_attention_heads": 6,
        "num_key_value_heads": 4});
    assert!(kernel_shapes(&bad).is_err());
}

#[test]
fn decode_buckets_reach_the_parallel_rows() {
    assert_eq!(decode_buckets(1), vec![1]);
    assert_eq!(decode_buckets(64), vec![1, 2, 4, 8, 16, 32, 64]);
    assert_eq!(decode_buckets(48), vec![1, 2, 4, 8, 16, 32, 64]);
}

/// Every ring candidate is one the launcher accepts: a head group dividing
/// the GQA group (at most 8), splits in 1 to 256 including the one-wave
/// count, and the three-warp flag only on the narrow head-dim-256 ring.
#[test]
fn ring_candidates_stay_inside_what_the_launcher_accepts() {
    for (g, rows) in [
        (
            AttnGeometry {
                hq: 32,
                hkv: 16,
                dim: 256,
            },
            1,
        ),
        (
            AttnGeometry {
                hq: 32,
                hkv: 4,
                dim: 512,
            },
            64,
        ),
    ] {
        let n_rep = g.hq / g.hkv;
        let c = ring_candidates(g, rows, 148);
        assert!(!c.is_empty());
        for t in &c {
            let (tg, sp, narrow, w3) = (
                t.param(0).unwrap(),
                t.param(1).unwrap(),
                t.param(2).unwrap(),
                t.param(3).unwrap(),
            );
            assert!((1..=8).contains(&tg) && n_rep as i64 % tg == 0, "{t}");
            assert!((1..=256).contains(&sp), "{t}");
            assert!(narrow == 0 || narrow == 1, "{t}");
            if g.dim == 256 && narrow == 1 {
                assert!(w3 == 0 || w3 == 1, "{t}");
            } else {
                assert_eq!(w3, -1, "{t}");
            }
        }
        let wave = (148 / ((g.hq / n_rep.min(8)) * rows)).clamp(1, 256) as i64;
        assert!(
            c.iter()
                .any(|t| t.param(0) == Some(n_rep.min(8) as i64) && t.param(1) == Some(wave)),
            "the rule's own launch is a candidate"
        );
    }
}
