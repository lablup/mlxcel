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

//! Row-invariant dense products (issue #3280): every row of an M-row kernel
//! product equals that row's one-row product byte for byte, on both the
//! narrow (split) and the wide variant, the values are a dot product, and
//! the scope routes [`dense`] as documented.

use super::*;
use crate::dtype::{BFLOAT16, FLOAT16, FLOAT32};
use crate::utils::array_to_vec_f32;

fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn array(rows: i32, cols: i32, seed: u64, dt: i32) -> UniquePtr<MlxArray> {
    let host = values((rows * cols) as usize, seed);
    crate::astype(&crate::from_slice_f32(&host, &[rows, cols]), dt)
}

fn bytes(x: &MlxArray) -> Vec<u8> {
    crate::array_to_raw_bytes(x)
}

/// Every row count of `x` in `dt` against `w` in `weight_dt`, scored in `dt`.
fn check(n: i32, k: i32, dt: i32, weight_dt: i32) {
    let w = array(n, k, 11, weight_dt);
    let x = array(MAX_ROWS, k, 5, dt);
    let wf = array_to_vec_f32(&crate::astype(&w, FLOAT32));
    let xf = array_to_vec_f32(&crate::astype(&x, FLOAT32));
    let alone: Vec<Vec<u8>> = (0..MAX_ROWS)
        .map(|r| bytes(&matvec(&crate::utils::slice_axis(&x, 0, r, r + 1), &w, dt).unwrap()))
        .collect();
    for rows in 2..=MAX_ROWS {
        let block = crate::utils::slice_axis(&x, 0, 0, rows);
        let full = matvec(&block, &w, dt).expect("kernel runs on Metal");
        for (r, one) in (0..rows).zip(&alone) {
            let row = crate::utils::slice_axis(&full, 0, r, r + 1);
            assert_eq!(&bytes(&row), one, "n {n} k {k} rows {rows} row {r}");
        }
        let got = array_to_vec_f32(&crate::astype(&full, FLOAT32));
        let tol = if dt == FLOAT32 { 1e-4 } else { 2e-2 };
        for r in 0..rows as usize {
            for c in 0..n as usize {
                let want: f64 = (0..k as usize)
                    .map(|i| f64::from(xf[r * k as usize + i]) * f64::from(wf[c * k as usize + i]))
                    .sum();
                let got = f64::from(got[r * n as usize + c]);
                assert!(
                    (got - want).abs() <= tol * (1.0 + want.abs()),
                    "n {n} k {k} row {r} col {c}: {got} vs {want}"
                );
            }
        }
    }
}

/// The f32 scores of a half-precision head, for one row, a full run, a run
/// with one row left over, and a batch: each row equals its one-row product,
/// and the values match `matmul` with a widened weight.
#[test]
fn f32_scores_need_no_widened_weight() {
    let w = array(1030, 64, 3, FLOAT16);
    if !available() {
        assert!(score_f32(&array(1, 64, 7, FLOAT32), &w).is_none());
        return;
    }
    let wide = crate::transpose(&crate::astype(&w, FLOAT32));
    for shape in [[1, 1, 64], [1, 8, 64], [1, 17, 64], [2, 6, 64]] {
        let rows = shape[0] * shape[1];
        let x = array(rows, 64, 7, FLOAT32);
        let scores = score_f32(&crate::reshape(&x, &shape), &w).expect("Metal");
        assert_eq!(crate::array_shape(&scores), [shape[0], shape[1], 1030]);
        assert_eq!(crate::array_dtype(&scores), FLOAT32);
        let scores = crate::reshape(&scores, &[rows, 1030]);
        for r in 0..rows {
            let row = |a: &MlxArray| crate::utils::slice_axis(a, 0, r, r + 1);
            let one = matvec(&row(&x), &w, FLOAT32).unwrap();
            assert_eq!(bytes(&row(&scores)), bytes(&one), "{rows} rows, row {r}");
        }
        let want = array_to_vec_f32(&crate::matmul(&x, &wide));
        for (got, want) in array_to_vec_f32(&scores).iter().zip(&want) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }
    let none = crate::zeros(&[1, 0, 64], FLOAT32);
    assert!(score_f32(&none, &w).is_none(), "no rows");
    let odd = array(1030, 62, 3, FLOAT16);
    assert!(
        score_f32(&array(9, 62, 7, FLOAT32), &odd).is_none(),
        "K % 4"
    );
}

#[test]
fn every_row_matches_its_one_row_product() {
    if !available() {
        eprintln!("skipping: no Metal kernels on this backend");
        return;
    }
    // Narrow (split K) variant, including K below one 128-wide stride.
    check(24, 64, FLOAT32, FLOAT32);
    check(130, 520, BFLOAT16, BFLOAT16);
    check(511, 64, FLOAT32, FLOAT16);
    // Wide variant. 4 to 8 f32 rows take the columns in tiles of four, and
    // these widths leave 0 to 3 columns for the last tile.
    check(512, 64, FLOAT32, BFLOAT16);
    check(601, 256, FLOAT32, FLOAT32);
    check(1030, 132, FLOAT32, FLOAT16);
    check(1031, 132, FLOAT32, FLOAT16);
    check(1030, 132, BFLOAT16, BFLOAT16);
}

#[test]
fn the_contract_refuses_unsupported_shapes() {
    if !available() {
        return;
    }
    let w = array(8, 64, 1, FLOAT32);
    assert!(
        matvec(&array(17, 64, 2, FLOAT32), &w, FLOAT32).is_none(),
        "17 rows"
    );
    assert!(
        matvec(
            &array(1, 62, 2, FLOAT32),
            &array(8, 62, 1, FLOAT32),
            FLOAT32
        )
        .is_none(),
        "K % 4"
    );
    assert!(
        matvec(&array(1, 32, 2, FLOAT32), &w, FLOAT32).is_none(),
        "K mismatch"
    );
}

#[test]
fn dense_is_plain_matmul_outside_a_scope_and_row_invariant_inside() {
    let w = array(40, 64, 3, BFLOAT16);
    let x = array(6, 64, 4, BFLOAT16);
    let plain = crate::matmul(&x, &crate::transpose(&w));
    assert_eq!(bytes(&dense(&x, &w)), bytes(&plain), "no scope: matmul");
    for kernel in [false, true] {
        let row = |r: i32| {
            let _scope = Scope::enter(Mode {
                kernel,
                verify_block: false,
            });
            dense(&crate::utils::slice_axis(&x, 0, r, r + 1), &w)
        };
        let block = {
            let _scope = Scope::enter(Mode {
                kernel,
                verify_block: true,
            });
            dense(&x, &w)
        };
        for r in 0..6 {
            let got = crate::utils::slice_axis(&block, 0, r, r + 1);
            assert_eq!(bytes(&got), bytes(&row(r)), "kernel {kernel} row {r}");
        }
    }
    assert!(mode().is_none(), "scopes restore the previous mode");
}

#[test]
fn per_position_splits_only_inside_a_verify_block() {
    let x = array(4, 8, 9, FLOAT32);
    let x = crate::reshape(&x, &[1, 4, 8]);
    let calls = std::cell::Cell::new(0);
    let f = |x: &MlxArray| {
        calls.set(calls.get() + 1);
        crate::copy(x)
    };
    per_position(&x, f);
    assert_eq!(calls.get(), 1);
    let _scope = Scope::enter(Mode {
        kernel: false,
        verify_block: true,
    });
    let y = per_position(&x, f);
    assert_eq!(calls.get(), 5);
    assert_eq!(bytes(&y), bytes(&x));
}

/// Issue #3409: MLX binds an array of fewer than 8 elements in the `constant`
/// address space, which the kernel source must accept. A tiny test model
/// (hidden size 4) multiplies exactly such a row; before the fix the Metal
/// library failed to build and the process aborted.
#[test]
fn a_tiny_row_or_weight_does_not_break_the_kernel_build() {
    if !available() {
        return;
    }
    for (n, k) in [(1, 4), (2, 4), (8, 4), (600, 4)] {
        let w = array(n, k, 3, FLOAT32);
        let x = array(2, k, 7, FLOAT32);
        let full = matvec(&x, &w, FLOAT32).expect("kernel runs on Metal");
        for r in 0..2 {
            let one = matvec(&crate::utils::slice_axis(&x, 0, r, r + 1), &w, FLOAT32).unwrap();
            let row = crate::utils::slice_axis(&full, 0, r, r + 1);
            assert_eq!(bytes(&row), bytes(&one), "n {n} k {k} row {r}");
        }
    }
}

/// A 4-bit affine projection of `n x k` built from `array` weights.
fn quantized_layer(n: i32, k: i32, group: i32, dt: i32) -> UnifiedLinear {
    let q = crate::quantize_weights(&array(n, k, 13, dt), group, 4);
    let mut weights = crate::weights::WeightMap::new();
    weights.insert("p.weight".to_string(), crate::quantized_weights_w(&q));
    weights.insert("p.scales".to_string(), crate::quantized_weights_scales(&q));
    weights.insert("p.biases".to_string(), crate::quantized_weights_biases(&q));
    UnifiedLinear::from_weights(&weights, "p", group, 4).expect("quantized layer")
}

/// Issue #4185: every row of a row-invariant quantized product equals its
/// one-row product byte for byte at every row count, across one and several
/// `qmv_wide` tiles, with MLX's `qmv_wide` left on; the values are the
/// layer's own product.
#[test]
fn quantized_rows_match_their_one_row_products() {
    if !quantized_available() {
        eprintln!("skipping: no row-invariant quantized kernel on this host");
        return;
    }
    for (n, k, group, dt) in [
        (64, 512, 64, BFLOAT16),
        (520, 1024, 128, BFLOAT16),
        (96, 768, 32, FLOAT32),
    ] {
        let layer = quantized_layer(n, k, group, dt);
        let x = array(33, k, 5, dt);
        let alone: Vec<Vec<u8>> = (0..33)
            .map(|r| {
                let row = crate::contiguous(&crate::utils::slice_axis(&x, 0, r, r + 1), false);
                bytes(&quantized(&layer, &row).expect("one-row product"))
            })
            .collect();
        for rows in [2, 3, 8, 9, 16, 33] {
            let block = crate::contiguous(&crate::utils::slice_axis(&x, 0, 0, rows), false);
            let full = quantized(&layer, &block).expect("block product");
            for r in 0..rows {
                let row = crate::utils::slice_axis(&full, 0, r, r + 1);
                assert_eq!(
                    bytes(&row),
                    alone[r as usize],
                    "n {n} k {k} rows {rows} row {r}"
                );
            }
            let reference = array_to_vec_f32(&crate::astype(&layer.forward(&block), FLOAT32));
            let got = array_to_vec_f32(&crate::astype(&full, FLOAT32));
            let tol = if dt == FLOAT32 { 1e-3 } else { 5e-2 };
            for (g, r) in got.iter().zip(&reference) {
                assert!((g - r).abs() <= tol * (1.0 + r.abs()), "{g} vs {r}");
            }
        }
    }
}

#[test]
fn quantized_declines_layers_it_does_not_take() {
    let dense = UnifiedLinear::Regular(crate::layers::Linear::new(array(8, 64, 1, FLOAT32), None));
    assert!(
        quantized(&dense, &array(1, 64, 2, FLOAT32)).is_none(),
        "dense"
    );
    if !quantized_available() {
        return;
    }
    let layer = quantized_layer(64, 512, 64, BFLOAT16);
    assert!(
        quantized(&layer, &array(1, 512, 2, FLOAT32)).is_none(),
        "x dtype differs from the scales"
    );
}

/// The affine planes of `layer`, rebuilt from `weight`, `scales` and
/// `biases` (copies of the layer's own unless replaced) under `group` and
/// `bits`, so a test can hand the kernel a checkpoint whose planes disagree.
fn quantized_parts(
    layer: &UnifiedLinear,
    edit: impl FnOnce(&mut crate::layers::QuantizedWeight),
) -> UnifiedLinear {
    let UnifiedLinear::Quantized { weight, .. } = layer else {
        panic!("a quantized layer");
    };
    let mut parts = crate::layers::QuantizedWeight {
        weight: crate::copy(&weight.weight),
        scales: crate::copy(&weight.scales),
        biases: weight.biases.as_ref().map(|b| crate::copy(b)),
        group_size: weight.group_size,
        bits: weight.bits,
        mode: weight.mode.clone(),
        global_scale: None,
        runtime_loras: Vec::new(),
        fp4_site: crate::fp4_runtime::Site::UNKNOWN,
        dense_fp4: crate::layers::DenseFp4Disposition::Legacy,
    };
    edit(&mut parts);
    UnifiedLinear::Quantized {
        weight: parts,
        bias: None,
    }
}

/// Planes a checkpoint can get wrong (a leading axis short by a row, a
/// packed width or group count that does not match the declared bits or
/// group size, a weight that is not `uint32`) are refused when the product
/// is built, before any GPU read, and so is an input with no K axis.
#[test]
fn quantized_refuses_planes_that_disagree() {
    if !quantized_available() {
        eprintln!("skipping: no row-invariant quantized kernel on this host");
        return;
    }
    let layer = quantized_layer(64, 512, 64, BFLOAT16);
    let x = array(4, 512, 2, BFLOAT16);
    assert!(quantized(&layer, &x).is_some(), "the well-formed layer");
    let short = |a: &MlxArray| {
        let shape = crate::array_shape(a);
        crate::slice(a, &[0, 0], &[shape[0] - 1, shape[1]])
    };
    let cases: Vec<(&str, UnifiedLinear)> = vec![
        (
            "scales short a row",
            quantized_parts(&layer, |p| p.scales = short(&p.scales)),
        ),
        (
            "biases short a row",
            quantized_parts(&layer, |p| p.biases = p.biases.as_ref().map(|b| short(b))),
        ),
        (
            "weight short a row",
            quantized_parts(&layer, |p| p.weight = short(&p.weight)),
        ),
        (
            "bits wider than the packing",
            quantized_parts(&layer, |p| p.bits = 8),
        ),
        (
            "bits narrower than the packing",
            quantized_parts(&layer, |p| p.bits = 2),
        ),
        (
            "group size off the scales",
            quantized_parts(&layer, |p| p.group_size = 32),
        ),
        ("seven bits", quantized_parts(&layer, |p| p.bits = 7)),
        (
            "weight not uint32",
            quantized_parts(&layer, |p| p.weight = crate::astype(&p.weight, FLOAT32)),
        ),
    ];
    for (what, bad) in &cases {
        assert!(quantized(bad, &x).is_none(), "{what}");
    }
    assert!(
        quantized(&layer, &array(4, 448, 2, BFLOAT16)).is_none(),
        "x's K differs from the weight's"
    );
    let scalar = crate::reshape(&array(1, 1, 2, BFLOAT16), &[]);
    assert!(quantized(&layer, &scalar).is_none(), "a scalar input");
}

/// An empty block yields an empty result, and strided views of the input
/// and of the planes give the bytes of their contiguous copies.
#[test]
fn quantized_takes_empty_and_strided_inputs() {
    if !quantized_available() {
        eprintln!("skipping: no row-invariant quantized kernel on this host");
        return;
    }
    for (n, k, group) in [(64, 512, 64), (520, 1024, 128)] {
        let layer = quantized_layer(n, k, group, BFLOAT16);
        let empty = crate::zeros(&[0, k], BFLOAT16);
        let y = quantized(&layer, &empty).expect("empty block");
        crate::eval(&y);
        assert_eq!(crate::array_shape(&y), vec![0, n]);

        let x = array(6, k, 3, BFLOAT16);
        let expected = bytes(&quantized(&layer, &x).expect("contiguous"));
        let strided = crate::transpose(&crate::contiguous(&crate::transpose(&x), false));
        assert_eq!(
            bytes(&quantized(&layer, &strided).expect("strided x")),
            expected,
            "n {n}: strided x"
        );
        let strided_planes = quantized_parts(&layer, |p| {
            let flip =
                |a: &MlxArray| crate::transpose(&crate::contiguous(&crate::transpose(a), false));
            p.scales = flip(&p.scales);
            p.biases = p.biases.as_ref().map(|b| flip(b));
            p.weight = flip(&p.weight);
        });
        assert_eq!(
            bytes(&quantized(&strided_planes, &x).expect("strided planes")),
            expected,
            "n {n}: strided planes"
        );
    }
}

/// Issue #4324. The kernels are CUDA's, but the split itself is plain slicing
/// and holds on every backend: outside the scope nothing changes, inside it
/// no chunk is wider than the rows `qmv` takes and the rows keep their order.
#[test]
fn quantized_rows_splits_only_inside_a_decode_rows_scope() {
    let x = crate::reshape(&array(16, 8, 9, FLOAT32), &[1, 16, 8]);
    let widths = std::cell::RefCell::new(Vec::new());
    let f = |x: &MlxArray| {
        widths.borrow_mut().push(crate::array_shape(x)[1]);
        crate::copy(x)
    };
    quantized_rows(&x, f);
    assert_eq!(widths.take(), [16], "no scope: one product");

    let scope = DecodeRowsScope::open();
    let y = quantized_rows(&x, f);
    assert_eq!(widths.take(), [7, 7, 2]);
    assert_eq!(bytes(&y), bytes(&x));
    quantized_rows(&crate::utils::slice_axis(&x, 1, 0, 7), f);
    assert_eq!(widths.take(), [7], "7 rows already run on qmv");
    // Two sequences are not a verify block.
    quantized_rows(&crate::reshape(&x, &[2, 8, 8]), f);
    assert_eq!(widths.take(), [8]);
    drop(scope);
    quantized_rows(&x, f);
    assert_eq!(widths.take(), [16], "the scope restores the previous state");
}

/// Row r of a block attends over exactly the keys its decode step has: the
/// cached ones and the block's own up to r.
#[test]
fn attention_rows_gives_each_row_the_keys_of_its_decode_step() {
    let (rows, keys) = (4, 11);
    let q = crate::reshape(&array(rows, 8, 3, FLOAT32), &[1, 1, rows, 8]);
    let k = crate::reshape(&array(keys, 8, 4, FLOAT32), &[1, 1, keys, 8]);
    let v = crate::reshape(&array(keys, 8, 5, FLOAT32), &[1, 1, keys, 8]);
    let one_row = |q: &MlxArray, k: &MlxArray, v: &MlxArray| {
        crate::layers::attention(q, k, v, 0.35, None, 0.0, 0)
    };
    assert!(attention_rows(&q, &k, &v, one_row).is_none(), "no scope");

    let scope = DecodeRowsScope::open();
    let seen = std::cell::RefCell::new(Vec::new());
    let block = attention_rows(&q, &k, &v, |q, k, v| {
        let shapes = (crate::array_shape(q), crate::array_shape(v));
        seen.borrow_mut().push((shapes.0[2], shapes.1[2]));
        one_row(q, k, v)
    })
    .expect("a block of one sequence");
    assert_eq!(seen.take(), [(1, 8), (1, 9), (1, 10), (1, 11)]);
    assert_eq!(crate::array_shape(&block), [1, 1, rows, 8]);

    // The public entry takes the same route, and the values are causal
    // attention's.
    let entry = crate::causal_attention(&q, &k, &v, 0.35, 0.0, 0);
    assert_eq!(bytes(&entry), bytes(&block));
    drop(scope);
    let whole = array_to_vec_f32(&crate::causal_attention(&q, &k, &v, 0.35, 0.0, 0));
    for (got, want) in array_to_vec_f32(&block).iter().zip(&whole) {
        assert!((got - want).abs() < 1e-4, "{got} vs {want}");
    }
}

#[test]
fn the_decode_rows_switch_reads_the_variable_as_mlx_does() {
    for on in ["1", "2", " 1 ", "+1", "-1", "1x"] {
        assert!(deterministic_from(Some(on)), "{on:?}");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("00"),
        Some("true"),
        Some("x1"),
    ] {
        assert!(!deterministic_from(off), "{off:?}");
    }
}

/// Only a multi-row block of one sequence may open the scope, and only with
/// the switch on, which this binary's environment decides.
#[test]
fn the_decode_rows_scope_opens_for_verify_blocks_only() {
    let tokens = |b: i32, l: i32| crate::from_slice_i32(&vec![1; (b * l) as usize], &[b, l]);
    for (b, l) in [(1, 1), (2, 4)] {
        assert!(
            DecodeRowsScope::enter(&tokens(b, l)).is_none(),
            "[{b}, {l}]"
        );
        assert!(!decode_rows());
    }
    let scope = DecodeRowsScope::enter(&tokens(1, 4));
    assert_eq!(scope.is_some(), decode_rows_available());
    assert_eq!(decode_rows(), decode_rows_available());
    drop(scope);
    assert!(!decode_rows());
}

/// Families that build the causal mask once per forward leave it out inside
/// the scope, so their attention reaches `attention_rows`. A band over an
/// outgrown window and a layer with sinks keep theirs.
#[test]
fn the_mask_builders_leave_a_plain_causal_mask_out_inside_the_scope() {
    use crate::utils::{
        PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
        softcap_prefill_causal_mask,
    };
    let _verify = crate::cache::DecodeLookaheadAppendScope::enter();
    let plain = PrefillAttention::new(4, 4, 16);
    let causal = |a| prefill_causal_mask(5, 20, 1, a, FLOAT32).is_some();
    let sliding = |window| {
        prefill_sliding_window_mask(5, 20, window, 1, plain, FLOAT32, SlidingPrefillKeys::Dense)
            .is_some()
    };
    let softcap = || softcap_prefill_causal_mask(5, 20, 50.0).is_some();
    assert!(causal(plain) && sliding(25) && softcap(), "no scope");

    let _scope = DecodeRowsScope::open();
    assert!(!causal(plain) && !sliding(25) && !softcap());
    assert!(causal(plain.with_sinks()) && sliding(24));
}

/// The fused SwiGLU MLP splits as its projections do.
#[test]
fn the_fused_swiglu_mlp_splits_inside_the_scope() {
    let (gate, up, down) = (
        quantized_layer(128, 64, 64, FLOAT32),
        quantized_layer(128, 64, 64, FLOAT32),
        quantized_layer(64, 128, 64, FLOAT32),
    );
    let x = crate::reshape(&array(9, 64, 21, FLOAT32), &[1, 9, 64]);
    let mlp = |x: &MlxArray| {
        crate::layers::compiled_swiglu_mlp(x, &gate, &up, &down).expect("one layout")
    };
    let (head, tail) = (
        mlp(&crate::utils::slice_axis(&x, 1, 0, 7)),
        mlp(&crate::utils::slice_axis(&x, 1, 7, 9)),
    );
    let chunks = crate::concatenate_many(&[&*head, &*tail], 1);
    let _scope = DecodeRowsScope::open();
    assert_eq!(bytes(&mlp(&x)), bytes(&chunks));
}

/// A fused QKV launcher runs per chunk, each rotated from its own position.
#[test]
fn quantized_qkv_rows_moves_the_position_with_each_chunk() {
    let x = crate::reshape(&array(9, 8, 22, FLOAT32), &[1, 9, 8]);
    let starts = std::cell::RefCell::new(Vec::new());
    let launch = |x: &MlxArray, start: i32| {
        let rows = crate::array_shape(x)[1];
        starts.borrow_mut().push((start, rows));
        let heads = crate::reshape(x, &[1, 1, rows, 8]);
        (crate::copy(&heads), crate::copy(&heads), heads)
    };
    quantized_qkv_rows(&x, launch);
    assert_eq!(starts.take(), [(0, 9)], "no scope: one launch");

    let _scope = DecodeRowsScope::open();
    let (q, k, v) = quantized_qkv_rows(&x, launch);
    assert_eq!(starts.take(), [(0, 7), (7, 2)]);
    for part in [&q, &k, &v] {
        assert_eq!(crate::array_shape(part), [1, 1, 9, 8]);
        assert_eq!(bytes(part), bytes(&x));
    }
}

/// Issue #4419: `in_row_chunks` keeps the leading shape and the row order
/// whatever the group size, on every backend.
#[test]
fn in_row_chunks_keeps_shape_and_row_order() {
    let x = crate::reshape(&array(12, 8, 3, FLOAT32), &[2, 6, 8]);
    let double = |rows: &MlxArray| crate::add(rows, rows);
    let whole = double(&x);
    for chunk in [1, 5, 7, 12, 64] {
        let chunked = in_row_chunks(&x, chunk, double);
        assert_eq!(crate::array_shape(&chunked), vec![2, 6, 8], "chunk {chunk}");
        assert_eq!(bytes(&chunked), bytes(&whole), "chunk {chunk}");
    }
}

/// Whether the CUDA decode-step products were measured on this device:
/// compute capability 12.1 (GB10). Elsewhere the tests print what they see,
/// since the callers' exactness probes decide there.
fn decode_step_rows_measured() -> bool {
    crate::cuda_arch::cuda_compute_capability() == Some((12, 1))
}

/// Issue #4419: on CUDA every row of a `decode_step_linear` block equals the
/// layer's own one-row forward byte for byte, for a quantized layer (groups
/// of at most 7 rows of the multirow `qmv`) and a dense one (`gemv_rows`), at
/// the widths the Glimmer and Inkling 2 drafters verify at and past
/// `gemv_rows::MAX_ROWS` (17 and 20 rows, a batched window's flattened rows,
/// which the dense layer runs as groups of at most 16). A plain block forward
/// does not: the same loop over `layer.forward(block)` is reported next to
/// it, and at 8 rows and more of the quantized layer, or 2 and more of the
/// dense one, it must differ somewhere or the helper is not needed.
#[test]
fn decode_step_linear_rows_match_one_row_forwards_on_cuda() {
    if !on_cuda() {
        eprintln!("skipping: decode-step row products are the CUDA route");
        return;
    }
    let measured = decode_step_rows_measured();
    let (n, k) = (1024, 2048);
    let dense =
        |dt: i32| UnifiedLinear::Regular(crate::layers::Linear::new(array(n, k, 21, dt), None));
    let layers = [
        ("4-bit", quantized_layer(n, k, 64, BFLOAT16), BFLOAT16),
        ("dense bf16", dense(BFLOAT16), BFLOAT16),
        ("dense f32", dense(FLOAT32), FLOAT32),
    ];
    for (name, layer, dt) in &layers {
        let x = array(20, k, 5, *dt);
        let mut plain_differs = false;
        for rows in [2, 4, 7, 8, 16, 17, 20] {
            let block = crate::reshape(&crate::utils::slice_axis(&x, 0, 0, rows), &[1, rows, k]);
            let exact = decode_step_linear(layer, &block);
            let plain = layer.forward(&block);
            assert_eq!(
                crate::array_shape(&exact),
                vec![1, rows, n],
                "{name} rows {rows}"
            );
            for r in 0..rows {
                let one = layer.forward(&crate::utils::slice_axis(&block, 1, r, r + 1));
                let row = |y: &MlxArray| bytes(&crate::utils::slice_axis(y, 1, r, r + 1));
                plain_differs |= row(&plain) != bytes(&one);
                if measured {
                    assert_eq!(row(&exact), bytes(&one), "{name} rows {rows} row {r}");
                } else if row(&exact) != bytes(&one) {
                    eprintln!("{name} rows {rows} row {r}: differs on this device");
                }
            }
        }
        if measured {
            assert!(
                plain_differs,
                "{name}: a plain block forward already matched every one-row forward"
            );
        }
    }
}

/// [`decode_step_dense`] is the same contract for a bare weight.
#[test]
fn decode_step_dense_rows_match_one_row_products_on_cuda() {
    if !on_cuda() {
        eprintln!("skipping: decode-step row products are the CUDA route");
        return;
    }
    let measured = decode_step_rows_measured();
    for (n, k, dt) in [
        (128, 2304, FLOAT32),
        (2304, 64, FLOAT32),
        (64, 4608, BFLOAT16),
    ] {
        let w = array(n, k, 31, dt);
        let x = array(20, k, 7, dt);
        for rows in [2, 8, 16, 17, 20] {
            let block = crate::reshape(&crate::utils::slice_axis(&x, 0, 0, rows), &[1, rows, k]);
            let exact = decode_step_dense(&block, &w);
            for r in 0..rows {
                let one = crate::matmul(
                    &crate::utils::slice_axis(&block, 1, r, r + 1),
                    &crate::transpose(&w),
                );
                let row = bytes(&crate::utils::slice_axis(&exact, 1, r, r + 1));
                if measured {
                    assert_eq!(row, bytes(&one), "n {n} k {k} rows {rows} row {r}");
                } else if row != bytes(&one) {
                    eprintln!("n {n} k {k} rows {rows} row {r}: differs on this device");
                }
            }
        }
    }
}

/// Issue #4419: a quantized layer with an active runtime LoRA term runs a
/// verify block one row at a time in `decode_step_linear`. The term is a
/// dense f32 product inside the layer's forward, so the 7-row groups a plain
/// quantized layer takes would move it off the one-row `gemv`: those groups
/// are reported next to it and, on the measured device, must differ from the
/// one-row forwards somewhere, or the LoRA arm is not needed.
#[test]
fn decode_step_linear_runs_lora_carrying_quantized_rows_alone_on_cuda() {
    if !on_cuda() {
        eprintln!("skipping: decode-step row products are the CUDA route");
        return;
    }
    let measured = decode_step_rows_measured();
    let (n, k, rank) = (1024, 2048, 16);
    let layer = quantized_parts(&quantized_layer(n, k, 64, BFLOAT16), |weight| {
        weight
            .runtime_loras
            .push(crate::runtime_lora::RuntimeLoraTerm {
                handle: crate::runtime_lora::SharedLoraScale::new(1.0),
                base_scale: 0.5,
                a_t: array(k, rank, 41, FLOAT32),
                b_t: array(rank, n, 43, FLOAT32),
            });
    });
    assert!(layer.has_active_runtime_lora());
    let x = array(16, k, 5, BFLOAT16);
    let mut grouped_differs = false;
    for rows in [2, 4, 7, 8, 16] {
        let block = crate::reshape(&crate::utils::slice_axis(&x, 0, 0, rows), &[1, rows, k]);
        let exact = decode_step_linear(&layer, &block);
        let grouped = in_row_chunks(&block, QMV_ROWS, |group| layer.forward(group));
        assert_eq!(crate::array_shape(&exact), vec![1, rows, n], "rows {rows}");
        for r in 0..rows {
            let one = layer.forward(&crate::utils::slice_axis(&block, 1, r, r + 1));
            let row = |y: &MlxArray| bytes(&crate::utils::slice_axis(y, 1, r, r + 1));
            assert_eq!(row(&exact), bytes(&one), "rows {rows} row {r}");
            grouped_differs |= row(&grouped) != bytes(&one);
        }
    }
    if measured {
        assert!(
            grouped_differs,
            "7-row groups of the LoRA-carrying layer already matched every one-row forward"
        );
    } else {
        eprintln!("7-row groups differ from one-row forwards on this device: {grouped_differs}");
    }
}

/// Issue #4419: the CUDA decode-step routes follow this thread's default
/// device, not only the backend MLX was built with. A CUDA build whose
/// default device is the CPU (`MLXCEL_DEVICE=cpu`) keeps the routes it took
/// before them, and its long decode attention is not the cuDNN one.
#[test]
fn on_cuda_follows_the_default_device() {
    let _lock = crate::streams::lock_default_device();
    let cuda = crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda;
    {
        let _cpu = crate::streams::DefaultDeviceGuard::cpu();
        assert!(!on_cuda(), "a CPU default device took the CUDA routes");
        assert!(long_context_decode_reproducible());
    }
    assert_eq!(on_cuda(), cuda && crate::ffi::default_device_is_gpu());
}
