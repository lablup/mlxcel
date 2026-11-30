// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Run the schedule with a model whose clip `c` predicts the constant `c`
/// for every frame, recording each clip's frame indices.
fn run(frames: usize, window: usize, overlap: usize) -> (Vec<f32>, Vec<Vec<usize>>) {
    let mut clips = Vec::new();
    let maps = buffered(frames, window, overlap, |indices| {
        let value = clips.len() as f32;
        clips.push(indices.to_vec());
        Ok(vec![vec![value]; indices.len()])
    })
    .unwrap();
    (maps.into_iter().map(|map| map[0]).collect(), clips)
}

#[test]
fn crossfade_weights_are_the_inner_points_of_a_linear_ramp() {
    assert!(crossfade_weights(0).is_empty());
    assert_eq!(crossfade_weights(1), [0.5]);
    assert_eq!(crossfade_weights(2), [1.0 - 1.0 / 3.0, 1.0 - 2.0 / 3.0]);
    assert_eq!(crossfade_weights(3), [0.75, 0.5, 0.25]);
}

#[test]
fn window_four_overlap_two_crossfades_the_held_frames() {
    let (values, clips) = run(6, 4, 2);
    assert_eq!(clips, [vec![0, 1, 2, 3], vec![2, 3, 4, 5]]);
    // Frames 2 and 3 move from clip 0 (value 0) to clip 1 (value 1).
    let [w2, w3] = [crossfade_weights(2)[0], crossfade_weights(2)[1]];
    let expected = [0.0, 0.0, (1.0 - w2), (1.0 - w3), 1.0, 1.0];
    assert_eq!(values, expected);
    assert!((values[2] - 1.0 / 3.0).abs() < 1e-7 && (values[3] - 2.0 / 3.0).abs() < 1e-7);
}

#[test]
fn a_partial_last_clip_reuses_the_held_context() {
    // Frame 4 arrives alone: flush re-predicts the last full window 1..=4 and
    // keeps only the held frames 2 and 3 plus the new frame 4.
    let (values, clips) = run(5, 4, 2);
    assert_eq!(clips, [vec![0, 1, 2, 3], vec![1, 2, 3, 4]]);
    assert_eq!(values.len(), 5);
    assert_eq!(&values[..2], &[0.0, 0.0]);
    assert_eq!(values[4], 1.0);
    assert!(values[2] > 0.0 && values[2] < values[3] && values[3] < 1.0);
}

#[test]
fn clips_shorter_than_the_window_run_once() {
    let (values, clips) = run(3, 16, 4);
    assert_eq!(clips, [vec![0, 1, 2]]);
    assert_eq!(values, [0.0; 3]);
    let (values, clips) = run(1, 16, 4);
    assert_eq!((values, clips), (vec![0.0], vec![vec![0]]));
    let (values, clips) = run(0, 16, 4);
    assert!(values.is_empty() && clips.is_empty());
}

#[test]
fn zero_overlap_tiles_the_video_without_crossfades() {
    let (values, clips) = run(5, 2, 0);
    assert_eq!(clips, [vec![0, 1], vec![2, 3], vec![4]]);
    assert_eq!(values, [0.0, 0.0, 1.0, 1.0, 2.0]);
    let (values, clips) = run(3, 1, 0);
    assert_eq!(clips, [vec![0], vec![1], vec![2]]);
    assert_eq!(values, [0.0, 1.0, 2.0]);
}

#[test]
fn the_largest_overlap_advances_one_frame_per_clip() {
    let (values, clips) = run(5, 3, 2);
    assert_eq!(clips, [vec![0, 1, 2], vec![1, 2, 3], vec![2, 3, 4]]);
    assert_eq!(values.len(), 5);
    assert_eq!(values[0], 0.0);
    assert_eq!(values[4], 2.0);
}

#[test]
fn an_enormous_window_reserves_only_the_frames_it_has() {
    // `window` comes from `--opts`; a huge value must not allocate up front.
    let (values, clips) = run(3, usize::MAX / 2, 4);
    assert_eq!((values, clips), (vec![0.0; 3], vec![vec![0, 1, 2]]));
}

#[test]
fn invalid_windows_are_rejected() {
    let never = |_: &[usize]| -> Result<Vec<Vec<f32>>> { unreachable!() };
    assert!(buffered(4, 0, 0, never).is_err());
    assert!(buffered(4, 4, 4, never).is_err());
    let short = buffered(4, 2, 0, |indices| Ok(vec![vec![0.0]; indices.len() - 1]));
    assert!(short.is_err());
}

#[test]
fn long_videos_schedule_in_linear_time() {
    // 200k frames: one clip per `window - overlap` new frames, each at most
    // one window long, with no quadratic rescans of earlier frames.
    let frames = 200_000;
    let mut calls = 0usize;
    let mut longest = 0usize;
    let maps = buffered(frames, 16, 4, |indices| {
        calls += 1;
        longest = longest.max(indices.len());
        Ok(vec![Vec::new(); indices.len()])
    })
    .unwrap();
    assert_eq!(maps.len(), frames);
    assert_eq!(calls, (frames - 4).div_ceil(12));
    assert_eq!(longest, 16);
}
