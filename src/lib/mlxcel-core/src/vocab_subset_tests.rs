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

//! The subset head against the full head it takes its rows from.

// A lone token range is a range here, never a list of its members.
#![allow(clippy::single_range_in_vec_init)]

use super::VocabSubsetHead;
use crate::layers::UnifiedEmbedding;
use crate::test_support::sampling_fixture::read;
use crate::weights::WeightMap;
use crate::{MlxArray, UniquePtr, array_dtype, array_shape, astype, dtype, ffi, from_slice_f32};

const ROWS: i32 = 5000;
const WIDTH: i32 = 512;

/// Pseudo-random values in -1..1, the same on every backend.
fn noise(rows: i32, columns: i32, seed: u64) -> UniquePtr<MlxArray> {
    let mut state = seed;
    let values: Vec<f32> = (0..rows * columns)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    from_slice_f32(&values, &[rows, columns])
}

fn dense(kind: i32) -> UnifiedEmbedding {
    let mut weights = WeightMap::new();
    weights.insert("t.weight".to_string(), astype(&noise(ROWS, WIDTH, 1), kind));
    UnifiedEmbedding::from_weights(&weights, "t", 0, 0).expect("dense table")
}

fn packed(mode: &str, group: i32, bits: i32) -> UnifiedEmbedding {
    let table = astype(&noise(ROWS, WIDTH, 1), dtype::BFLOAT16);
    let triple = ffi::quantize_weights_with_mode(&table, group, bits, mode);
    let mut weights = WeightMap::new();
    weights.insert("t.weight".to_string(), ffi::quantized_weights_w(&triple));
    weights.insert(
        "t.scales".to_string(),
        ffi::quantized_weights_scales(&triple),
    );
    if ffi::quantized_weights_has_biases(&triple) {
        weights.insert(
            "t.biases".to_string(),
            ffi::quantized_weights_biases(&triple),
        );
    }
    UnifiedEmbedding::from_weights(&weights, "t", group, bits).expect("packed table")
}

fn tables() -> Vec<(String, UnifiedEmbedding)> {
    let mut tables = vec![
        ("bf16".to_string(), dense(dtype::BFLOAT16)),
        ("f32".to_string(), dense(dtype::FLOAT32)),
    ];
    for (mode, group, bits) in [
        ("affine", 64, 2),
        ("affine", 64, 3),
        ("affine", 64, 4),
        ("affine", 32, 4),
        ("affine", 64, 6),
        ("affine", 64, 8),
        ("mxfp4", 32, 4),
        ("mxfp8", 32, 8),
        ("nvfp4", 16, 4),
    ] {
        tables.push((
            format!("{mode} {bits}-bit/{group}"),
            packed(mode, group, bits),
        ));
    }
    tables
}

/// One range, several with a lone stop token, and a range smaller than any
/// kernel's large-output path.
#[test]
fn scores_equal_the_full_head_on_the_kept_tokens() {
    for (name, table) in tables() {
        for rows in [1, 3] {
            let hidden = astype(&noise(rows, WIDTH, 7), dtype::BFLOAT16);
            let full_array = table.as_linear(&hidden);
            let full = read(&full_array);
            for ranges in [
                vec![0..4500],
                vec![700..701],
                vec![12..13, 14..15, 100..4900],
                vec![0..1, 4999..5000],
            ] {
                let head = VocabSubsetHead::new(&table, &ranges).expect(&name);
                let scores = head.scores(&hidden);
                assert_eq!(array_dtype(&scores), array_dtype(&full_array), "{name}");
                assert_eq!(array_shape(&scores), [rows, head.len() as i32]);
                let kept: Vec<usize> = ranges
                    .iter()
                    .cloned()
                    .flatten()
                    .map(|id| id as usize)
                    .collect();
                let expected: Vec<f32> = full
                    .chunks_exact(ROWS as usize)
                    .flat_map(|row| kept.iter().map(|&id| row[id]))
                    .collect();
                // A dense float32 subset can run another GEMM kernel than the
                // full product and sum in another order, so it is allowed the
                // probabilistic bound of a WIDTH-term sum, sqrt(WIDTH) * u *
                // sum |h * w|, with sum |h * w| = WIDTH / 4 for these uniform
                // [-1, 1] inputs (3.4e-4; measured up to 3.4e-5 on ROCm). A
                // wrong token is off by O(1). Every other table is exact, except
                // on ROCm, where the narrower product can run another kernel
                // (hipBLASLt for a dense bf16 table, the QMM tuner's routes for
                // a packed one) and land one bf16 step (2^-7 relative) off.
                let bf16_step = cfg!(feature = "rocm") && name != "f32";
                let worst = read(&scores)
                    .iter()
                    .zip(&expected)
                    .fold(0.0f32, |worst, (a, b)| {
                        let allowed = if bf16_step { b.abs() / 128.0 } else { 0.0 };
                        worst.max((a - b).abs() - allowed)
                    });
                let f32_bound = (WIDTH as f32).sqrt() * f32::EPSILON * (WIDTH / 4) as f32;
                let bound = if name == "f32" { f32_bound } else { 0.0 };
                assert!(worst <= bound, "{name}, {rows} rows, {ranges:?}: {worst:e}");
            }
        }
    }
}

/// A rotated packed table rotates the hidden state first, for the subset too.
#[test]
fn a_rotated_table_keeps_its_rotation() {
    let UnifiedEmbedding::Quantized(table) = packed("affine", 64, 4) else {
        panic!("a packed table");
    };
    let signs: Vec<f32> = (0..WIDTH)
        .map(|at| if at % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let table = UnifiedEmbedding::HadamardQuantized {
        table,
        block: WIDTH,
        signs: Some(from_slice_f32(&signs, &[WIDTH])),
    };
    let hidden = astype(&noise(1, WIDTH, 7), dtype::BFLOAT16);
    let full = read(&table.as_linear(&hidden));
    let head = VocabSubsetHead::new(&table, &[3..4, 10..4000]).expect("head");
    let scores = read(&head.scores(&hidden));
    assert_eq!(scores[0], full[3]);
    assert_eq!(scores[1..], full[10..4000]);
}

#[test]
fn positions_and_tokens_translate_both_ways() {
    let head = VocabSubsetHead::new(&dense(dtype::FLOAT32), &[2..3, 4..5, 10..20]).expect("head");
    assert_eq!(head.len(), 12);
    let tokens: Vec<i32> = (0..12).map(|at| head.token(at).expect("token")).collect();
    assert_eq!(tokens, [2, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    assert_eq!(head.token(12), None);
    for (at, &token) in tokens.iter().enumerate() {
        assert_eq!(head.index_of(token), Some(at));
    }
    for token in [-1, 0, 3, 9, 20, i32::MAX] {
        assert_eq!(head.index_of(token), None);
    }
}

#[test]
fn unusable_ranges_and_tables_are_refused_by_name() {
    let table = dense(dtype::FLOAT32);
    let error = |ranges: &[std::ops::Range<i32>]| {
        VocabSubsetHead::new(&table, ranges).err().expect("refused")
    };
    assert!(error(&[]).contains("at least one token"));
    for ranges in [
        vec![5..5],
        vec![-1..4],
        vec![0..ROWS + 1],
        vec![4..8, 7..9],
        vec![7..9, 4..5],
    ] {
        assert!(error(&ranges).contains("ascending"), "{ranges:?}");
    }

    // A plane that is not stored per row cannot be gathered.
    let UnifiedEmbedding::Quantized(mut table) = packed("mxfp4", 32, 4) else {
        panic!("a packed table");
    };
    table.scales = ffi::slice(&table.scales, &[0, 0], &[1, WIDTH / 32]);
    let refusal = VocabSubsetHead::new(&UnifiedEmbedding::Quantized(table), &[0..4])
        .err()
        .expect("refused");
    assert!(
        refusal.contains("scales") && refusal.contains("mxfp4"),
        "{refusal}"
    );
}

/// A runtime adapter adds terms the kept rows do not hold.
#[test]
fn a_table_with_an_active_adapter_is_refused() {
    use crate::runtime_lora::{PendingLoraEmbeddingTerm, SharedLoraScale, stage_with_embeddings};
    let handle = SharedLoraScale::new(1.0);
    let term = PendingLoraEmbeddingTerm {
        handle: handle.clone(),
        base_scale: 1.0,
        a: from_slice_f32(&[1.0, 2.0, 3.0], &[3, 1]),
        b: from_slice_f32(&[1.0, 10.0], &[1, 2]),
    };
    stage_with_embeddings(
        std::collections::HashMap::new(),
        std::collections::HashMap::from([("lora".to_string(), vec![term])]),
    );
    let mut weights = WeightMap::new();
    weights.insert(
        "lora.weight".to_string(),
        from_slice_f32(&[0.0; 6], &[3, 2]),
    );
    let table = UnifiedEmbedding::from_weights(&weights, "lora", 0, 0).expect("table");
    let refusal = VocabSubsetHead::new(&table, &[0..2])
        .err()
        .expect("refused");
    assert!(refusal.contains("LoRA"), "{refusal}");
}
