// Copyright 2025-2026 Lablup Inc.
// Copyright 2026 OpenBMB and the HuggingFace Inc. team.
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

//! Canvas M-RoPE for one unpadded prefill sequence.
//!
//! Portions of this file are derived from OpenBMB's CanvasRoPE via mlx-vlm
//! (https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/minicpmv4_7/rope.py,
//! commit e928101a), Copyright 2026 OpenBMB and the HuggingFace Inc. team,
//! licensed under the Apache License, Version 2.0. See the top-level NOTICE
//! file for the attribution carried forward.

use std::ops::Range;

use anyhow::{Result, ensure};

#[derive(Debug, Clone, Copy)]
pub(crate) struct CanvasMarkers {
    pub image_start_id: i32,
    pub image_end_id: i32,
    pub slice_start_id: i32,
    pub slice_end_id: i32,
    pub newline_id: i32,
}

impl CanvasMarkers {
    fn contains(self, id: i32) -> bool {
        [
            self.image_start_id,
            self.image_end_id,
            self.slice_start_id,
            self.slice_end_id,
            self.newline_id,
        ]
        .contains(&id)
    }
}

struct Crop {
    tokens: Range<usize>,
    height: usize,
    width: usize,
}

/// Input grids are in placeholder order, in ViT patch units (not merged units).
/// The result is axis-major [3, 1, L] and the scalar decode delta.
pub(crate) fn canvas_rope_index(
    ids: &[i32],
    modalities: &[u8],
    grids: &[(i32, i32)],
    merge_factor: usize,
    markers: CanvasMarkers,
) -> Result<(Vec<i32>, i32)> {
    ensure!(
        ids.len() == modalities.len(),
        "{} tokens but {} modality ids",
        ids.len(),
        modalities.len()
    );
    ensure!(
        matches!(merge_factor, 2 | 4),
        "unsupported spatial merge factor {merge_factor}"
    );
    let mut frames: Vec<Vec<Crop>> = Vec::new();
    let mut idx = 0;
    let mut runs = Vec::new();
    while idx < modalities.len() {
        let start = idx;
        let modality = modalities[idx];
        idx += 1;
        while idx < modalities.len() && modalities[idx] == modality {
            idx += 1;
        }
        if modality != 0 {
            ensure!(
                matches!(modality, 1 | 2),
                "unknown modality {modality} at token {start}"
            );
            runs.push(start..idx);
        }
    }
    ensure!(
        runs.len() == grids.len(),
        "span {}: {} placeholder spans but {} crop grids",
        runs.len().min(grids.len()),
        runs.len(),
        grids.len()
    );
    for (index, (tokens, &(h, w))) in runs.into_iter().zip(grids).enumerate() {
        let factor = merge_factor as i32;
        ensure!(
            h > 0 && w > 0 && h % factor == 0 && w % factor == 0,
            "span {index}: grid {h}x{w} must be positive and divisible by merge factor {factor}"
        );
        let height = (h / factor) as usize;
        let width = (w / factor) as usize;
        let expected_positions = height.checked_mul(width).ok_or_else(|| {
            anyhow::anyhow!("span {index}: merged grid {height}x{width} overflows")
        })?;
        ensure!(
            expected_positions == tokens.len(),
            "span {index}: merged grid has {expected_positions} positions but placeholder span has {} tokens",
            tokens.len()
        );
        ensure!(
            tokens.start > 0,
            "span {index}: missing opening marker at token 0"
        );
        if frames.is_empty() || ids[tokens.start - 1] != markers.slice_start_id {
            frames.push(Vec::new());
        }
        frames.last_mut().unwrap().push(Crop {
            tokens,
            height,
            width,
        });
    }

    let mut positions = vec![[0usize; 3]; ids.len()];
    let mut cursor = 0;
    let mut origin = 0;
    for frame in &frames {
        let (thumb, slices) = frame.split_first().unwrap();
        let start = thumb.tokens.start - 1;
        let mut end = frame.last().unwrap().tokens.end;
        while end < ids.len() && markers.contains(ids[end]) {
            end += 1;
        }
        // Adjacent frames share a marker-only gap, already covered by the
        // previous frame's halo. Only intervening text advances the origin.
        if cursor < start {
            write_text(&mut positions[cursor..start], origin);
            origin += start - cursor;
        }
        positions[start..end].fill([origin; 3]);
        let before = origin.saturating_sub(1);
        positions[start] = [origin, before, before];

        let (mut canvas_h, mut canvas_w) = (thumb.height, thumb.width);
        let mut cols = 1;
        if let Some(first) = slices.first() {
            cols = slices
                .windows(2)
                .position(|pair| pair[1].tokens.start - pair[0].tokens.end > 2)
                .map_or(slices.len(), |k| k + 1);
            if !slices.len().is_multiple_of(cols) {
                cols = slices.len();
            }
            canvas_h = slices.len() / cols * first.height;
            canvas_w = cols * first.width;
        }
        if thumb.tokens.end < end {
            positions[thumb.tokens.end] = [origin, origin + canvas_h, origin + canvas_w];
        }
        for (k, pos) in positions[thumb.tokens.clone()].iter_mut().enumerate() {
            *pos = [
                origin,
                origin + coord(k / thumb.width, thumb.height, canvas_h),
                origin + coord(k % thumb.width, thumb.width, canvas_w),
            ];
        }
        for (index, slice) in slices.iter().enumerate() {
            let top = origin + index / cols * slices[0].height;
            let left = origin + index % cols * slices[0].width;
            positions[slice.tokens.start - 1] = [origin, top, left];
            if slice.tokens.end < end {
                positions[slice.tokens.end] =
                    [origin, top + slice.height - 1, left + slice.width - 1];
            }
            for (k, pos) in positions[slice.tokens.clone()].iter_mut().enumerate() {
                *pos = [origin, top + k / slice.width, left + k % slice.width];
            }
            if let Some(next) = slices.get(index + 1)
                && next.tokens.start - slice.tokens.end > 2
            {
                positions[slice.tokens.end + 1..next.tokens.start - 1].fill([
                    origin,
                    top + slices[0].height - 1,
                    origin + canvas_w,
                ]);
            }
        }
        origin += canvas_h.max(canvas_w) + 1;
        cursor = end;
    }
    write_text(&mut positions[cursor..], origin);
    let next = positions.iter().flatten().max().map_or(0, |x| x + 1);
    let delta = i32::try_from(next)? - i32::try_from(ids.len())?;
    let mut flat = Vec::with_capacity(ids.len() * 3);
    for axis in 0..3 {
        for position in &positions {
            flat.push(position[axis] as i32);
        }
    }
    Ok((flat, delta))
}

fn write_text(positions: &mut [[usize; 3]], origin: usize) {
    for (offset, pos) in positions.iter_mut().enumerate() {
        *pos = [origin + offset; 3];
    }
}

/// NumPy rint(linspace(0, extent-1, count)), including ties-to-even.
fn coord(index: usize, count: usize, extent: usize) -> usize {
    if count <= 1 {
        return 0;
    }
    if index == count - 1 {
        return extent - 1;
    }
    let step = (extent - 1) as f64 / (count - 1) as f64;
    (index as f64 * step).round_ties_even() as usize
}

#[cfg(test)]
#[path = "minicpmv4_7_rope_tests.rs"]
mod tests;
