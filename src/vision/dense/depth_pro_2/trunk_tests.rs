// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use mlxcel_core::utils::array_to_vec_f32;

use super::*;

/// Deterministic values in `[-scale, scale]`.
pub(super) fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn insert(weights: &mut WeightMap, key: &str, shape: &[i32], seed: u64, scale: f32, offset: f32) {
    let count = shape.iter().product::<i32>() as usize;
    let data: Vec<f32> = values(count, seed, scale)
        .iter()
        .map(|v| v + offset)
        .collect();
    weights.insert(key.into(), mlxcel_core::from_slice_f32(&data, shape));
}

const DIM: usize = 8;

fn tiny_backbone() -> Backbone {
    Backbone {
        dim: DIM,
        depth: 3,
        heads: 2,
        gated: false,
    }
}

/// A three-block, width-8 DINOv3 trunk with block 1 as its only cross-frame
/// block and every block tapped.
fn tiny_trunk() -> Dinov3Trunk {
    let d = DIM as i32;
    let mut w = WeightMap::new();
    insert(&mut w, "t.cls_token", &[1, 1, d], 1, 0.5, 0.0);
    insert(&mut w, "t.reg_token", &[1, 4, d], 2, 0.5, 0.0);
    insert(
        &mut w,
        "t.patch_embed.proj.weight",
        &[d, 16, 16, 3],
        3,
        0.05,
        0.0,
    );
    insert(&mut w, "t.patch_embed.proj.bias", &[d], 4, 0.1, 0.0);
    for block in 0..3u64 {
        let p = format!("t.blocks.{block}");
        let seed = 100 * (block + 1);
        insert(&mut w, &format!("{p}.norm1.weight"), &[d], seed, 0.1, 1.0);
        insert(&mut w, &format!("{p}.norm1.bias"), &[d], seed + 1, 0.1, 0.0);
        insert(
            &mut w,
            &format!("{p}.norm2.weight"),
            &[d],
            seed + 2,
            0.1,
            1.0,
        );
        insert(&mut w, &format!("{p}.norm2.bias"), &[d], seed + 3, 0.1, 0.0);
        insert(
            &mut w,
            &format!("{p}.attn.qkv.weight"),
            &[3 * d, d],
            seed + 4,
            0.5,
            0.0,
        );
        insert(
            &mut w,
            &format!("{p}.attn.proj.weight"),
            &[d, d],
            seed + 5,
            0.5,
            0.0,
        );
        insert(
            &mut w,
            &format!("{p}.attn.proj.bias"),
            &[d],
            seed + 6,
            0.1,
            0.0,
        );
        insert(&mut w, &format!("{p}.gamma_1"), &[d], seed + 7, 0.2, 0.5);
        insert(&mut w, &format!("{p}.gamma_2"), &[d], seed + 8, 0.2, 0.5);
        insert(
            &mut w,
            &format!("{p}.mlp.fc1.weight"),
            &[4 * d, d],
            seed + 9,
            0.5,
            0.0,
        );
        insert(
            &mut w,
            &format!("{p}.mlp.fc1.bias"),
            &[4 * d],
            seed + 10,
            0.1,
            0.0,
        );
        insert(
            &mut w,
            &format!("{p}.mlp.fc2.weight"),
            &[d, 4 * d],
            seed + 11,
            0.5,
            0.0,
        );
        insert(
            &mut w,
            &format!("{p}.mlp.fc2.bias"),
            &[d],
            seed + 12,
            0.1,
            0.0,
        );
    }
    Dinov3Trunk::load(&w, "t", tiny_backbone(), &[0, 1, 2], &[1]).unwrap()
}

/// `[frames, 32, 32, 3]`: a 2x2 patch grid per frame.
fn frames(count: usize, seed: u64) -> Array {
    let data = values(count * 32 * 32 * 3, seed, 1.0);
    mlxcel_core::from_slice_f32(&data, &[count as i32, 32, 32, 3])
}

fn frame_of(features: &[Array], frame: i32) -> Vec<Vec<f32>> {
    features
        .iter()
        .map(|feature| {
            let mut stop = mlxcel_core::array_shape(feature);
            stop[0] = frame + 1;
            let start = [frame, 0, 0];
            array_to_vec_f32(&mlxcel_core::slice(feature, &start, &stop))
        })
        .collect()
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs())
        })
        .fold(0.0, f32::max)
}

fn concat_frames(a: &MlxArray, b: &MlxArray) -> Array {
    mlxcel_core::concatenate(a, b, 0)
}

#[test]
fn rope_table_for_a_3x5_grid_normalizes_both_axes_by_the_longer_side() {
    let (sin, cos) = rotary_tables(3, 5, 8).unwrap();
    assert_eq!((sin.len(), cos.len()), (15 * 8, 15 * 8));
    // side = 5, so both axes step by 2/5 from -0.8: rows -0.8, -0.4, 0.0
    // (not -2/3, 0, 2/3 as per-axis normalization would give).
    let rows = [-0.8f64, -0.4, 0.0];
    let columns = [-0.8f64, -0.4, 0.0, 0.4, 0.8];
    // head_dim 8: two frequencies, periods 100 ** (0 * 4/8) = 1 and 100 ** 0.5 = 10.
    let periods = [1.0f64, 10.0];
    for (row, y) in rows.iter().enumerate() {
        for (column, x) in columns.iter().enumerate() {
            let token = row * 5 + column;
            let angles: Vec<f64> = [y, x]
                .iter()
                .flat_map(|coord| {
                    periods
                        .iter()
                        .map(move |p| 2.0 * std::f64::consts::PI * *coord / p)
                })
                .collect();
            for half in 0..2 {
                for (index, angle) in angles.iter().enumerate() {
                    let at = token * 8 + half * 4 + index;
                    assert!(
                        (f64::from(sin[at]) - angle.sin()).abs() < 2e-6,
                        "sin[{row},{column}]"
                    );
                    assert!(
                        (f64::from(cos[at]) - angle.cos()).abs() < 2e-6,
                        "cos[{row},{column}]"
                    );
                }
            }
        }
    }
    // The centre row sits at y = 0: its y angles vanish.
    assert_eq!(sin[2 * 5 * 8], 0.0);
    assert_eq!(cos[2 * 5 * 8], 1.0);
}

#[test]
fn rope_table_rejects_empty_grids_and_bad_head_widths() {
    assert!(rotary_tables(0, 5, 8).is_err());
    assert!(rotary_tables(3, 0, 8).is_err());
    assert!(rotary_tables(3, 5, 6).is_err());
    assert!(rotary_tables(3, 5, 0).is_err());
    // A 1x1 grid sits at the centre of both axes.
    let (sin, cos) = rotary_tables(1, 1, 4).unwrap();
    assert_eq!(sin, [0.0; 4]);
    assert_eq!(cos, [1.0; 4]);
}

#[test]
fn chunked_attention_matches_one_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let q = mlxcel_core::from_slice_f32(&values(2 * 10 * 4, 7, 1.0), &[1, 2, 10, 4]);
    let k = mlxcel_core::from_slice_f32(&values(2 * 7 * 4, 8, 1.0), &[1, 2, 7, 4]);
    let v = mlxcel_core::from_slice_f32(&values(2 * 7 * 4, 9, 1.0), &[1, 2, 7, 4]);
    let whole = array_to_vec_f32(&attention_with_limit(&q, &k, &v, 0.5, usize::MAX));
    // Three query rows per chunk: four chunks, the last one short.
    let chunked = attention_with_limit(&q, &k, &v, 0.5, 2 * 7 * 3);
    assert_eq!(mlxcel_core::array_shape(&chunked), [1, 2, 10, 4]);
    let chunked = array_to_vec_f32(&chunked);
    assert!(max_diff(std::slice::from_ref(&whole), &[chunked]) < 1e-6);
    // A limit below one row still makes progress, one row at a time.
    let rows = array_to_vec_f32(&attention_with_limit(&q, &k, &v, 0.5, 1));
    assert!(max_diff(&[whole], &[rows]) < 1e-6);
}

#[test]
fn single_frame_joint_equals_independent() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = tiny_trunk();
    let input = frames(1, 11);
    let (joint, grid) = trunk.encode(&input, CrossFrame::Joint).unwrap();
    let (alone, _) = trunk.encode(&input, CrossFrame::Independent).unwrap();
    assert_eq!(grid, (2, 2));
    assert_eq!(joint.len(), 3);
    assert_eq!(mlxcel_core::array_shape(&joint[0]), [1, 9, DIM as i32]);
    assert_eq!(max_diff(&frame_of(&joint, 0), &frame_of(&alone, 0)), 0.0);
}

#[test]
fn joint_clip_attends_across_frames_and_keeps_prefixes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = tiny_trunk();
    let clip = concat_frames(&frames(1, 11), &frames(1, 12));
    let (joint, _) = trunk.encode(&clip, CrossFrame::Joint).unwrap();
    let (alone, _) = trunk.encode(&clip, CrossFrame::Independent).unwrap();
    let (joint1, alone1) = (frame_of(&joint, 1), frame_of(&alone, 1));
    // Tap 0 precedes the cross-frame block; taps 1 and 2 see the other frame.
    assert_eq!(max_diff(&joint1[..1], &alone1[..1]), 0.0);
    assert!(max_diff(&joint1[1..2], &alone1[1..2]) > 1e-4);
    // The cross-frame block leaves each frame's five prefix tokens untouched.
    let prefix = |tap: &[f32]| tap[..5 * DIM].to_vec();
    assert_eq!(prefix(&joint1[1]), prefix(&joint1[0]));
}

#[test]
fn cached_frames_match_joint_attention_over_the_same_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = tiny_trunk();
    let (first, second) = (frames(1, 11), frames(1, 12));
    let mut cache = CrossFrameCache::new(2);
    let (cached0, _) = trunk
        .encode(&first, CrossFrame::Cached(&mut cache))
        .unwrap();
    let (cached1, _) = trunk
        .encode(&second, CrossFrame::Cached(&mut cache))
        .unwrap();
    let (alone0, _) = trunk.encode(&first, CrossFrame::Independent).unwrap();
    let (joint, _) = trunk
        .encode(&concat_frames(&first, &second), CrossFrame::Joint)
        .unwrap();
    // The first frame only sees itself; the second sees the pooled prefix and
    // both frames' patches, exactly as the jointly attended clip does.
    assert!(max_diff(&frame_of(&cached0, 0), &frame_of(&alone0, 0)) < 1e-5);
    assert!(max_diff(&frame_of(&cached1, 0), &frame_of(&joint, 1)) < 1e-5);
    assert!(cached1.len() == 3 && cache.layers.len() == 1);
    assert!(
        trunk
            .encode(
                &concat_frames(&first, &second),
                CrossFrame::Cached(&mut cache)
            )
            .is_err()
    );
}

#[test]
fn an_enormous_ring_window_allocates_per_frame() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = tiny_trunk();
    let mut cache = CrossFrameCache::new(usize::MAX);
    let (cached, _) = trunk
        .encode(&frames(1, 11), CrossFrame::Cached(&mut cache))
        .unwrap();
    let (alone, _) = trunk
        .encode(&frames(1, 11), CrossFrame::Independent)
        .unwrap();
    assert!(max_diff(&frame_of(&cached, 0), &frame_of(&alone, 0)) < 1e-5);
    assert_eq!(cache.layers[&1].keys.len(), 1);
}

#[test]
fn a_one_frame_ring_forgets_earlier_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = tiny_trunk();
    let (first, second) = (frames(1, 11), frames(1, 12));
    let mut cache = CrossFrameCache::new(1);
    trunk
        .encode(&first, CrossFrame::Cached(&mut cache))
        .unwrap();
    let (cached, _) = trunk
        .encode(&second, CrossFrame::Cached(&mut cache))
        .unwrap();
    let (alone, _) = trunk.encode(&second, CrossFrame::Independent).unwrap();
    assert!(max_diff(&frame_of(&cached, 0), &frame_of(&alone, 0)) < 1e-5);
    let layer = &cache.layers[&1];
    assert_eq!((layer.seen, layer.keys.len()), (2, 1));
}
