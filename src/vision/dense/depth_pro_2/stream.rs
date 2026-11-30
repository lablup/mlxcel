// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Buffered video schedule (mlx-vlm `generate.py`: `DepthStream` in buffered
//! mode, driven by `infer_video`).
//!
//! The schedule is kept apart from the model so its clip boundaries and
//! crossfade weights can be tested without a checkpoint. `predict` receives
//! the source frame indices of one clip, which the model attends jointly, and
//! returns one inverse-depth map per index.

use std::collections::VecDeque;

use anyhow::{Result, ensure};

/// Run upstream's buffered stream over `frames` frames: clips of `window`
/// frames, each new clip re-predicting the `overlap` frames still held from
/// the previous one, which are crossfaded with a linear ramp. Returns one map
/// per frame, in order.
pub fn buffered<F>(
    frames: usize,
    window: usize,
    overlap: usize,
    mut predict: F,
) -> Result<Vec<Vec<f32>>>
where
    F: FnMut(&[usize]) -> Result<Vec<Vec<f32>>>,
{
    ensure!(window >= 1, "Window must contain at least one frame");
    ensure!(
        overlap < window,
        "Overlap must be nonnegative and smaller than the window"
    );
    let mut stream = Stream {
        window,
        overlap,
        // `window` is user input; never reserve more than the video holds.
        clip: VecDeque::with_capacity(window.min(frames)),
        pending: Vec::new(),
        new_frames: 0,
        done: Vec::with_capacity(frames),
    };
    for frame in 0..frames {
        if stream.clip.len() == window {
            stream.clip.pop_front();
        }
        stream.clip.push_back(frame);
        stream.new_frames += 1;
        if stream.pending.len() + stream.new_frames >= window {
            stream.predict(stream.clip.len(), overlap, &mut predict)?;
        }
    }
    // `flush()`
    if stream.new_frames > 0 {
        let count = if overlap > 0 {
            stream.clip.len()
        } else {
            stream.new_frames
        };
        stream.predict(count, 0, &mut predict)?;
    } else {
        let held = std::mem::take(&mut stream.pending);
        stream.done.extend(held);
    }
    ensure!(
        stream.done.len() == frames,
        "Depth Pro 2 stream emitted {} of {frames} frames",
        stream.done.len()
    );
    Ok(stream.done)
}

/// `mx.linspace(1, 0, held + 2)[1:-1]`: the weight kept on the previous clip's
/// prediction for each held frame.
pub fn crossfade_weights(held: usize) -> Vec<f32> {
    let steps = (held + 1) as f32;
    (1..=held).map(|index| 1.0 - index as f32 / steps).collect()
}

struct Stream {
    window: usize,
    overlap: usize,
    clip: VecDeque<usize>,
    pending: Vec<Vec<f32>>,
    new_frames: usize,
    done: Vec<Vec<f32>>,
}

impl Stream {
    fn predict<F>(&mut self, length: usize, keep: usize, predict: &mut F) -> Result<()>
    where
        F: FnMut(&[usize]) -> Result<Vec<Vec<f32>>>,
    {
        debug_assert!(self.window > self.overlap);
        let indices: Vec<usize> = self
            .clip
            .iter()
            .skip(self.clip.len() - length)
            .copied()
            .collect();
        let mut inverse = predict(&indices)?;
        ensure!(
            inverse.len() == length,
            "Depth Pro 2 clip returned {} maps for {length} frames",
            inverse.len()
        );
        let held = self.pending.len();
        let skip = length
            .checked_sub(held + self.new_frames)
            .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 stream lost track of held frames"))?;
        let mut inverse = inverse.split_off(skip);
        self.new_frames = 0;
        let fresh = inverse.split_off(held);
        for ((kept, update), weight) in self
            .pending
            .iter_mut()
            .zip(&inverse)
            .zip(crossfade_weights(held))
        {
            ensure!(
                kept.len() == update.len(),
                "Depth Pro 2 crossfade maps differ in size"
            );
            let other = 1.0 - weight;
            for (kept, &update) in kept.iter_mut().zip(update) {
                *kept = weight * *kept + other * update;
            }
        }
        self.pending.extend(fresh);
        let count = self.pending.len().saturating_sub(keep);
        let rest = self.pending.split_off(count);
        self.done.extend(std::mem::replace(&mut self.pending, rest));
        Ok(())
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
