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

#[test]
fn affine_4bit_checkpoints_list_their_dense_projection_shapes() {
    // Qwen3-4B-4bit's config.
    let cfg = json!({"model_type": "qwen3", "hidden_size": 2560,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 9728, "vocab_size": 151936,
        "quantization": {"group_size": 64, "bits": 4}});
    let dims: Vec<(usize, usize, usize)> = affine_shapes(&cfg)
        .iter()
        .map(|s| (s.n, s.k, s.group))
        .collect();
    assert_eq!(
        dims,
        vec![
            (4096, 2560, 64),
            (1024, 2560, 64),
            (2560, 4096, 64),
            (9728, 2560, 64),
            (2560, 9728, 64),
            (151936, 2560, 64),
        ]
    );
    // NVFP4, 8-bit and unquantized checkpoints never reach the kernel.
    let nvfp4 = json!({"hidden_size": 2560, "num_attention_heads": 32,
        "quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}});
    assert!(affine_shapes(&nvfp4).is_empty());
    let q8 = json!({"hidden_size": 2560, "num_attention_heads": 32,
        "quantization": {"group_size": 64, "bits": 8}});
    assert!(affine_shapes(&q8).is_empty());
    assert!(affine_shapes(&json!({"hidden_size": 2560, "num_attention_heads": 32})).is_empty());
}

#[test]
fn affine_layout_candidates_leave_out_layouts_the_launcher_would_replace() {
    use mlxcel_core::autotune::ops::kernel_tactic_ops::affine_layout_candidates;
    // 2560 inputs = 20 steps: nv 3 does not divide it.
    assert_eq!(
        affine_layout_candidates(2560),
        vec![21, 22, 41, 42, 81, 82, 84, 161, 162, 321]
    );
    // 9728 inputs = 76 steps.
    assert!(!affine_layout_candidates(9728).contains(&83));
    // An odd step count keeps only the one-step layouts.
    assert_eq!(
        affine_layout_candidates(128 * 19),
        vec![21, 41, 81, 161, 321]
    );
}

#[test]
fn hip_head_tuning_rejects_fixed_or_unsupported_layouts() {
    let mut heads = [64, 128, 256, 512, 768]
        .map(|dim| AttnGeometry { hq: 8, hkv: 2, dim })
        .to_vec();
    let mut width = Some(5376);
    let mut unsupported = heads.clone();
    assert!(hip_norm_shapes(&mut unsupported, &mut width, false, false).is_err());
    hip_norm_shapes(&mut heads, &mut width, true, false).unwrap();
    assert_eq!(
        heads.iter().map(|g| g.dim).collect::<Vec<_>>(),
        [128, 256, 512]
    );
    assert_eq!(width, None);
    width = Some(5376);
    hip_norm_shapes(&mut heads, &mut width, false, true).unwrap();
    assert!(heads.is_empty());
    assert_eq!(width, Some(5376));
    for w in [0, 9, 8200] {
        assert!(hip_norm_shapes(&mut heads, &mut Some(w), false, true).is_err());
    }
}

#[test]
fn rocm_qmm_exact_qwen_kv_and_nvfp4_mlp_only() {
    let qwen = json!({"hidden_size":4096,"num_attention_heads":32,"num_key_value_heads":8,
        "head_dim":128,"quantization":{"bits":4,"group_size":64}});
    assert_eq!(
        rocm_shapes(&qwen, "affine4", 9, true),
        [Shape {
            m: 9,
            n: 1024,
            k: 4096,
            group: 64
        }]
    );
    assert!(rocm_shapes(&qwen, "mxfp4", 9, true).is_empty());
    let gemma = json!({"text_config":{"hidden_size":5376,"intermediate_size":21504}});
    assert_eq!(
        rocm_shapes(&gemma, "nvfp4", 16, true),
        [Shape {
            m: 16,
            n: 21504,
            k: 5376,
            group: 16
        }]
    );
}

/// Both writers of this command replace their own table and nothing else.
#[test]
fn the_kernel_tuners_keep_the_sections_they_do_not_own() {
    use mlxcel_core::autotune::catalog::TuningProfile;
    use mlxcel_core::autotune::kernel_tactics::KernelTactic;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let device = DeviceSignature {
        name: "AMD".into(),
        arch: Some("gfx1151".into()),
    };
    let model = ModelSignature {
        model_type: "gemma4".into(),
        quantization: "nvfp4".into(),
        hidden_size: 8,
        num_hidden_layers: 2,
    };
    let mut old = serde_json::to_value(TuningProfile::empty_for(&device, &model)).unwrap();
    old["env"] = json!({"MLXCEL_PREFILL_CHUNK": "1024"});
    old["workload"] = json!({"parallel": 4});
    old["precision"] = json!({"schema": 1, "entries": [{"unreadable": true}]});
    old["later"] = json!({"x": 1});
    old["rocm_slots"] = json!({"uma": true, "ctx_size": 1, "kv_unified": true, "pairs": 5,
        "greedy_matches": true, "slab_plan": true, "prefill_rows": true, "kv_scatter": true});
    std::fs::write(&path, old.to_string()).unwrap();
    let load =
        || -> Value { serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap() };
    let tactic = KernelTactic {
        op: "gemma_norm_lane".into(),
        geometry: 8,
        rows: 8,
        value: 1,
    };
    write_tactics(&path, &device, &model, vec![tactic], None).unwrap();
    let mut expected = old.clone();
    expected["kernel_tactics"] =
        json!([{"op": "gemma_norm_lane", "geometry": 8, "rows": 8, "value": 1}]);
    assert_eq!(load(), expected);

    let table = json!({"abi": 1, "version": "1", "arch": "gfx1151", "hip_runtime": 1,
        "rocblas": true, "hipblaslt": true, "wmma": true, "quant": "nvfp4", "dtype": "bf16",
        "bias": false, "transpose": true, "stride": "row_contiguous", "cells": []});
    let qmm: QmmProfile = serde_json::from_value(table.clone()).unwrap();
    write_rocm_qmm(&path, &device, &model, qmm).unwrap();
    expected["rocm_qmm"] = table;
    assert_eq!(load(), expected);

    std::fs::write(&path, "[]").unwrap();
    assert!(write_tactics(&path, &device, &model, vec![], None).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "[]");
}
