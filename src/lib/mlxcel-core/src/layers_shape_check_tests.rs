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

//! The config-against-checkpoint shape checks (issue #4451): each layout that
//! is served today passes at its logical shape, and a module of another shape
//! is a load error that names the tensor and both shapes.

use super::{FusedQKVLinear, UnifiedEmbedding, UnifiedLinear, check_head_geometry};
use crate::{MlxArray, UniquePtr, dtype, ffi, weights::WeightMap};

fn dense(rows: i32, width: i32) -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..rows * width)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
        .collect();
    ffi::from_slice_f32(&values, &[rows, width])
}

/// Layouts by name: `(mode, group_size, bits)`. `None` is a dense plane.
const LAYOUTS: [Option<(&str, i32, i32)>; 6] = [
    None,
    Some(("affine", 64, 4)),
    Some(("affine", 32, 8)),
    // 3-bit codes do not divide 32, so the stored width is not `32 / bits`.
    Some(("affine", 64, 3)),
    Some(("mxfp4", 32, 4)),
    Some(("nvfp4", 16, 4)),
];

fn insert(
    weights: &mut WeightMap,
    prefix: &str,
    layout: Option<(&str, i32, i32)>,
    rows: i32,
    width: i32,
) {
    let plane = dense(rows, width);
    let Some((mode, group_size, bits)) = layout else {
        weights.insert(format!("{prefix}.weight"), plane);
        return;
    };
    let packed = if mode == "affine" {
        ffi::quantize_weights(&plane, group_size, bits)
    } else {
        ffi::quantize_weights_with_mode(&plane, group_size, bits, mode)
    };
    weights.insert(
        format!("{prefix}.weight"),
        ffi::quantized_weights_w(&packed),
    );
    weights.insert(
        format!("{prefix}.scales"),
        ffi::quantized_weights_scales(&packed),
    );
    if mode == "affine" {
        weights.insert(
            format!("{prefix}.biases"),
            ffi::quantized_weights_biases(&packed),
        );
    }
}

/// The pair a config declares for `layout`; a dense checkpoint declares none
/// and gets the constructors' default.
fn declared(layout: Option<(&str, i32, i32)>) -> (i32, i32) {
    layout.map_or((64, 4), |(_, group_size, bits)| (group_size, bits))
}

fn linear(layout: Option<(&str, i32, i32)>, rows: i32, width: i32) -> UnifiedLinear {
    let mut weights = WeightMap::new();
    insert(&mut weights, "mlp.up_proj", layout, rows, width);
    let (group_size, bits) = declared(layout);
    UnifiedLinear::from_weights(&weights, "mlp.up_proj", group_size, bits).expect("loads")
}

#[track_caller]
fn assert_names(err: &str, parts: &[&str]) {
    for part in parts {
        assert!(err.contains(part), "missing {part:?} in: {err}");
    }
}

#[test]
fn every_layout_of_the_right_shape_passes() {
    let _lock = crate::streams::lock_default_device();
    for layout in LAYOUTS {
        linear(layout, 6, 192)
            .check_shape("mlp.up_proj", 192, 6)
            .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
    }
}

#[test]
fn a_linear_of_another_width_names_the_tensor_and_both_shapes() {
    let _lock = crate::streams::lock_default_device();
    for layout in LAYOUTS {
        let layer = linear(layout, 6, 192);
        let rows = layer.check_shape("mlp.up_proj", 192, 12).unwrap_err();
        assert_names(&rows, &["mlp.up_proj.weight", "[12, 192]", "[6, 192]"]);
        let width = layer.check_shape("mlp.up_proj", 384, 6).unwrap_err();
        assert_names(&width, &["mlp.up_proj.weight", "[6, 384]", "[6, 192]"]);
    }
}

/// The scales describe 3 groups of 32 (96 inputs), but the packed words hold
/// only 64. MLX compares the two at the first forward and throws.
#[test]
fn a_packed_weight_that_disagrees_with_its_scales_is_refused() {
    let _lock = crate::streams::lock_default_device();
    let weights = WeightMap::from([
        ("p.weight".to_string(), ffi::zeros(&[6, 8], dtype::UINT32)),
        ("p.scales".to_string(), ffi::zeros(&[6, 3], dtype::UINT8)),
    ]);
    let layer = UnifiedLinear::from_weights_with_mode(&weights, "p", 32, 4, "mxfp4")
        .expect("the loader compares only the leading axes");
    let err = layer.check_shape("p", 96, 6).unwrap_err();
    assert_names(&err, &["p.weight", "[6, 8]", "[6, 3]"]);
}

#[test]
fn a_linear_bias_must_fit_the_output_width() {
    let _lock = crate::streams::lock_default_device();
    let with_bias = |shape: &[i32]| {
        let mut weights = WeightMap::new();
        insert(&mut weights, "p", None, 6, 64);
        weights.insert("p.bias".into(), ffi::zeros(shape, dtype::FLOAT32));
        UnifiedLinear::from_weights(&weights, "p", 64, 4)
            .expect("loads")
            .check_shape("p", 64, 6)
    };
    with_bias(&[6]).expect("a bias of the output width");
    for broadcast in [&[1][..], &[], &[1, 6], &[1, 1, 1]] {
        with_bias(broadcast).unwrap_or_else(|e| panic!("{broadcast:?} broadcasts: {e}"));
    }
    assert_names(&with_bias(&[3]).unwrap_err(), &["p.bias", "[6]", "[3]"]);
    // A fourth axis would raise the rank of the activation.
    for shape in [&[1, 1, 1, 1][..], &[6, 6], &[6, 1]] {
        assert_names(
            &with_bias(shape).unwrap_err(),
            &["p.bias", &format!("{shape:?}")],
        );
    }
}

/// An LM head may have any positive number of rows, and nothing else may
/// differ from what the forward needs.
#[test]
fn a_head_is_checked_on_everything_but_its_row_count() {
    let _lock = crate::streams::lock_default_device();
    let head = |shape: &[i32], bias: Option<&[i32]>| {
        let mut weights = WeightMap::new();
        weights.insert("lm_head.weight".into(), ffi::zeros(shape, dtype::FLOAT32));
        if let Some(bias) = bias {
            weights.insert("lm_head.bias".into(), ffi::zeros(bias, dtype::FLOAT32));
        }
        UnifiedLinear::from_weights_with_input_width(&weights, "lm_head", 64, 4, 64).map(|_| ())
    };
    for rows in [1, 9, 10, 16] {
        head(&[rows, 64], None).expect("any row count");
        head(&[rows, 64], Some(&[rows])).expect("a bias of the same length");
    }
    for shape in [&[10, 32][..], &[64], &[3, 10, 64], &[0, 64]] {
        let err = head(shape, None).unwrap_err();
        assert_names(&err, &["lm_head.weight", &format!("{shape:?}")]);
    }
    let err = head(&[10, 64], Some(&[7])).unwrap_err();
    assert_names(&err, &["lm_head.bias", "[10]", "[7]"]);
}

#[test]
fn an_undeclared_vocab_size_accepts_any_table_with_a_row() {
    let _lock = crate::streams::lock_default_device();
    let table = |rows: i32| {
        let mut weights = WeightMap::new();
        weights.insert("e.weight".into(), ffi::zeros(&[rows, 64], dtype::FLOAT32));
        UnifiedEmbedding::from_weights(&weights, "e", 64, 4).expect("loads")
    };
    table(3).check_shape("e", 0, 64).expect("any row count");
    let err = table(3).check_shape("e", 0, 32).unwrap_err();
    assert_names(&err, &["e.weight", "[3, 32]", "[3, 64]"]);
    let err = table(0).check_shape("e", 0, 64).unwrap_err();
    assert_names(&err, &["e.weight", "no rows"]);
}

fn embedding(layout: Option<(&str, i32, i32)>, rows: i32) -> Result<UnifiedEmbedding, String> {
    let mut weights = WeightMap::new();
    insert(&mut weights, "model.embed_tokens", layout, rows, 192);
    let (group_size, bits) = declared(layout);
    UnifiedEmbedding::from_weights_with_shape(
        &weights,
        "model.embed_tokens",
        group_size,
        bits,
        10,
        192,
    )
}

#[test]
fn an_exact_or_padded_table_passes_and_a_short_one_is_refused() {
    let _lock = crate::streams::lock_default_device();
    for layout in LAYOUTS {
        embedding(layout, 10).unwrap_or_else(|e| panic!("exact {layout:?}: {e}"));
        embedding(layout, 16).unwrap_or_else(|e| panic!("padded {layout:?}: {e}"));
        let short = embedding(layout, 9).err().expect("short table");
        assert_names(
            &short,
            &["model.embed_tokens.weight", "9 rows", "vocab_size 10"],
        );
        let table = embedding(layout, 10).expect("exact table");
        let width = table
            .check_shape("model.embed_tokens", 10, 128)
            .unwrap_err();
        assert_names(
            &width,
            &["model.embed_tokens.weight", "[10, 128]", "[10, 192]"],
        );
    }
}

/// 4 query heads and 2 key/value heads of width 16 over 192 inputs.
fn qkv(
    layout: Option<(&str, i32, i32)>,
    rows: [i32; 3],
    width: i32,
) -> Result<FusedQKVLinear, String> {
    let mut weights = WeightMap::new();
    for (plane, rows) in ["q_proj", "k_proj", "v_proj"].into_iter().zip(rows) {
        insert(&mut weights, &format!("attn.{plane}"), layout, rows, width);
    }
    let (group_size, bits) = declared(layout);
    FusedQKVLinear::from_weights_separate_with_width(
        &weights, "attn", group_size, bits, 4, 2, 16, 192,
    )
}

#[test]
fn separate_qkv_planes_are_checked_one_by_one() {
    let _lock = crate::streams::lock_default_device();
    for layout in LAYOUTS {
        qkv(layout, [64, 32, 32], 192).unwrap_or_else(|e| panic!("{layout:?}: {e}"));
        // The rows add up to the right total, so only a check per plane sees it.
        let swapped = qkv(layout, [32, 64, 32], 192).err().expect("swapped rows");
        assert_names(&swapped, &["attn.q_proj.weight", "[64, 192]", "32"]);
        let short = qkv(layout, [64, 32, 16], 192).err().expect("short values");
        assert_names(&short, &["attn.v_proj.weight", "[32, 192]", "16"]);
        let narrow = qkv(layout, [64, 32, 32], 384).err().expect("wide input");
        assert_names(&narrow, &["attn.q_proj.weight", "[64, 192]", "[64, 384]"]);
    }
}

/// Dense planes of different input widths used to reach `concatenate`, which
/// aborts the process inside the load.
#[test]
fn a_dense_plane_of_another_input_width_is_refused_before_the_concatenation() {
    let _lock = crate::streams::lock_default_device();
    let mut weights = WeightMap::new();
    insert(&mut weights, "attn.q_proj", None, 64, 192);
    insert(&mut weights, "attn.k_proj", None, 32, 128);
    insert(&mut weights, "attn.v_proj", None, 32, 192);
    let err =
        FusedQKVLinear::from_weights_separate_with_width(&weights, "attn", 64, 4, 4, 2, 16, 192)
            .err()
            .expect("narrow keys");
    assert_names(&err, &["attn.k_proj.weight", "[32, 192]", "[32, 128]"]);
}

/// The loader drops a companion that only some of the planes have.
#[test]
fn a_companion_that_one_fused_plane_lacks_is_refused() {
    let _lock = crate::streams::lock_default_device();
    let load = |weights: &WeightMap| {
        FusedQKVLinear::from_weights_separate_with_width(weights, "attn", 64, 4, 4, 2, 16, 192)
            .map(|_| ())
    };
    for layout in [None, LAYOUTS[1]] {
        let mut weights = WeightMap::new();
        for (plane, rows) in [("q_proj", 64), ("k_proj", 32), ("v_proj", 32)] {
            insert(&mut weights, &format!("attn.{plane}"), layout, rows, 192);
            let bias = ffi::zeros(&[rows], dtype::FLOAT32);
            weights.insert(format!("attn.{plane}.bias"), bias);
        }
        load(&weights).expect("all three biases");
        weights.remove("attn.k_proj.bias");
        assert_names(&load(&weights).unwrap_err(), &["attn.k_proj.bias"]);
    }
}

#[test]
fn head_counts_no_attention_can_run_with_are_refused() {
    for (heads, kv_heads, head_dim) in [(4, 4, 16), (4, 2, 16), (4, 1, 16)] {
        check_head_geometry("attn", heads, kv_heads, head_dim).expect("a valid split");
    }
    for (heads, kv_heads, head_dim) in [(0, 1, 16), (4, 0, 16), (4, 3, 16), (4, 2, 0), (-4, 2, 16)]
    {
        let err = check_head_geometry("attn", heads, kv_heads, head_dim).unwrap_err();
        assert_names(&err, &["attn", &format!("{kv_heads} key/value heads")]);
    }
}

/// A mixed-precision layer keeps its planes apart, and each is checked.
#[test]
fn split_qkv_planes_are_checked_too() {
    let _lock = crate::streams::lock_default_device();
    let build = |v_width: i32| {
        let mut weights = WeightMap::new();
        insert(&mut weights, "attn.q_proj", LAYOUTS[1], 64, 192);
        insert(&mut weights, "attn.k_proj", LAYOUTS[1], 32, 192);
        insert(
            &mut weights,
            "attn.v_proj",
            Some(("affine", 64, 8)),
            32,
            v_width,
        );
        FusedQKVLinear::from_weights_separate_with_width(&weights, "attn", 64, 4, 4, 2, 16, 192)
    };
    let mixed = build(192).expect("mixed 4 and 8 bit planes load");
    assert!(mixed.qkv_proj.is_split());
    let err = build(384).err().expect("wide values");
    assert_names(&err, &["attn.v_proj.weight", "[32, 192]", "[32, 384]"]);
}
