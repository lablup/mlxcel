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

//! What a caller asks the DiT for, and the checks that run before any model
//! work.

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, dtype};

/// Channels of one latent frame.
pub const LATENT_CHANNELS: i32 = 128;
/// Rows of a window pass, whatever the length of the song in it.
pub const WINDOW_FRAMES: usize = 768;
/// Music tokens are `0..MUSIC_TOKENS`.
pub const MUSIC_TOKENS: u32 = 32_768;
/// Solver intervals by default. The checkpoint's `sampler.num_steps` (50) is
/// for another solver.
pub const DEFAULT_STEPS: u32 = 15;

/// Most solver intervals a request may ask for, the limit image requests have.
pub const MAX_STEPS: u32 = 1000;

/// Which frames one call covers.
#[derive(Clone, Copy)]
pub enum LatentMode<'a> {
    /// The complete song in one pass.
    WholeSong,
    /// Up to [`WINDOW_FRAMES`] frames, continuing already decided latents.
    Window {
        /// `[n, 128]` latents of the window's first `n` frames; `n` is below
        /// the number of tokens.
        reference: Option<&'a MlxArray>,
        /// How many of the last reference frames may still change. They are
        /// cross-faded from the reference to the new result; the frames
        /// before them come back bit for bit.
        redo: usize,
    },
}

/// One call to [`super::AceMusicDit::generate`].
#[derive(Clone, Copy)]
pub struct LatentRequest<'a> {
    pub mode: LatentMode<'a>,
    pub seed: u64,
    /// Solver intervals; the model is evaluated once more than this.
    pub steps: u32,
    /// 1 runs the conditional model alone. Any other value adds an
    /// unconditional pass to every evaluation.
    pub cfg_scale: f64,
    /// Initial noise in place of the seeded one: `[frames, 128]`, or
    /// `[768, 128]` for a window.
    pub noise: Option<&'a MlxArray>,
}

impl<'a> LatentRequest<'a> {
    #[must_use]
    pub fn new(mode: LatentMode<'a>, seed: u64) -> Self {
        Self {
            mode,
            seed,
            steps: DEFAULT_STEPS,
            cfg_scale: 1.0,
            noise: None,
        }
    }
}

/// Row counts of a checked request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    /// Frames of the song, one per token.
    pub frames: i32,
    /// Audio rows the model sees.
    pub rows: i32,
    /// Audio rows that take part in attention and in the reversed scans.
    pub attended: i32,
    /// Whether rows past the song get mask embedding 0 instead of 1.
    pub mark_padding: bool,
    /// Reference frames, and how many of them are copied unchanged.
    pub reference: i32,
    pub locked: i32,
}

fn check_latents(name: &str, x: &MlxArray) -> Result<i32> {
    let shape = mlxcel_core::array_shape(x);
    let float = dtype::is_float(mlxcel_core::array_dtype(x));
    if !float || shape.len() != 2 || shape[1] != LATENT_CHANNELS {
        bail!("{name} must be a float array of shape [frames, {LATENT_CHANNELS}], got {shape:?}");
    }
    Ok(shape[0])
}

impl Layout {
    /// Check `request` for `tokens`. `max_rows` is how many audio rows the
    /// checkpoint's time embedding covers, at least [`WINDOW_FRAMES`].
    pub fn check(tokens: &[u32], request: &LatentRequest<'_>, max_rows: usize) -> Result<Self> {
        let frames = tokens.len();
        if frames == 0 {
            bail!("the DiT needs at least one music token, got 0");
        }
        if let Some((at, token)) = tokens
            .iter()
            .enumerate()
            .find(|(_, token)| **token >= MUSIC_TOKENS)
        {
            bail!("music token {token} at position {at} is out of range 0..{MUSIC_TOKENS}");
        }
        if !(1..=MAX_STEPS).contains(&request.steps) {
            bail!("steps must be in 1..={MAX_STEPS}, got {}", request.steps);
        }
        // Guidance runs in float32, where a finite f64 may not be.
        if !(request.cfg_scale as f32).is_finite() {
            bail!(
                "cfg_scale must be finite in float32, got {}",
                request.cfg_scale
            );
        }
        let limit = match request.mode {
            // An odd song takes one row more than it has frames.
            LatentMode::WholeSong => max_rows - max_rows % 2,
            LatentMode::Window { .. } => WINDOW_FRAMES,
        };
        if frames > limit {
            bail!("{frames} music tokens exceed the limit of {limit} for this mode");
        }
        let frames = frames as i32;

        let layout = match request.mode {
            LatentMode::WholeSong => {
                let rows = frames + frames % 2;
                Self {
                    frames,
                    rows,
                    attended: rows,
                    mark_padding: true,
                    reference: 0,
                    locked: 0,
                }
            }
            LatentMode::Window { reference, redo } => {
                let length = reference
                    .map(|r| check_latents("reference", r))
                    .transpose()?
                    .unwrap_or(0);
                if length >= frames {
                    bail!("the reference has {length} frames, not fewer than the {frames} tokens");
                }
                let Some(locked) = i32::try_from(redo).ok().and_then(|redo| {
                    let locked = length.checked_sub(redo)?;
                    (locked >= 0).then_some(locked)
                }) else {
                    bail!("redo ({redo}) exceeds the {length} reference frames");
                };
                Self {
                    frames,
                    rows: WINDOW_FRAMES as i32,
                    attended: frames,
                    mark_padding: false,
                    reference: length,
                    locked,
                }
            }
        };
        if let Some(noise) = request.noise {
            let found = check_latents("noise", noise)?;
            let whole = matches!(request.mode, LatentMode::WholeSong);
            if found != frames && (whole || found != layout.rows) {
                let rows = layout.rows;
                let allowed = if whole {
                    format!("{frames}")
                } else {
                    format!("{frames} or {rows}")
                };
                bail!("noise has {found} frames, expected {allowed}");
            }
        }
        Ok(layout)
    }
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
