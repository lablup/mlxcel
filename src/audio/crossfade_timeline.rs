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

//! One continuous PCM signal out of overlapping windows of a frame sequence
//! that is still growing.
//!
//! A renderer turns whole windows of frames into audio, and neighbours share
//! `window - hop` frames. [`CrossfadeTimeline`] says which window to render
//! next, crossfades the shared part linearly, and gives every sample out once,
//! as soon as no later window can change it. The rendering may arrive in
//! pieces of any length; how it is cut never changes a sample.
//!
//! ```text
//! frames   0        512      768       1280       (window 768, hop 512)
//! first    |--------|~~~~~~~~|
//! second            |~~~~~~~~|---------|~~~~~~~~|
//! final    after first: ..512          after second: ..1024
//! ```
//!
//! The rest of `src/audio` has no such part: `overlap_chunks` plans a decode
//! of known length and cuts in the overlap instead of fading, and `istft` adds
//! windowed spectrum frames.
//!
//! Follows the fixed-window mode of ACE-Music's `acemusic/timeline.py` at
//! commit d51f48d9 (Apache License 2.0). See `NOTICE`.
//!
//! Used by: the ACE-Music streaming mode

use std::ops::Range;

/// Geometry of the windows and of the audio they are rendered to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CrossfadeConfig {
    /// Most frames in a window.
    pub window_frames: usize,
    /// Frames between the starts of two windows; at most `window_frames`.
    pub hop_frames: usize,
    /// Output samples per frame and channel.
    pub samples_per_frame: usize,
    /// Interleaved channels.
    pub channels: usize,
}

/// A window to render.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimelineWindow {
    pub frames: Range<usize>,
    /// How many of the first frames the previous window held too.
    pub overlap: usize,
    /// No window follows this one.
    pub last: bool,
}

/// The window being rendered.
#[derive(Debug)]
struct Open {
    /// Values of the window, over all channels, and how many have arrived.
    length: usize,
    received: usize,
    /// How many of its values are final.
    stable: usize,
    /// Fade length in samples per channel.
    fade: usize,
    /// The values that are not final yet.
    tail: Vec<f32>,
}

/// See the [module documentation](self).
#[derive(Debug)]
pub(crate) struct CrossfadeTimeline {
    config: CrossfadeConfig,
    /// Frames the windows so far cover.
    covered: usize,
    /// Samples per channel given out.
    published: usize,
    /// What the last window rendered after `published`, interleaved.
    pending: Vec<f32>,
    open: Option<Open>,
}

impl CrossfadeTimeline {
    /// # Errors
    ///
    /// When a count is zero, the hop is longer than the window, or a window
    /// has more samples than can be counted.
    pub(crate) fn new(config: CrossfadeConfig) -> Result<Self, String> {
        let CrossfadeConfig {
            window_frames,
            hop_frames,
            samples_per_frame,
            channels,
        } = config;
        if hop_frames == 0 || samples_per_frame == 0 || channels == 0 {
            return Err("hop, samples per frame and channels must be nonzero".to_string());
        }
        if hop_frames > window_frames {
            return Err(format!(
                "a hop of {hop_frames} frames leaves gaps between windows of {window_frames}"
            ));
        }
        window_frames
            .checked_mul(samples_per_frame)
            .and_then(|samples| samples.checked_mul(channels))
            .ok_or("a window exceeds the sample range")?;
        Ok(Self {
            config,
            covered: 0,
            published: 0,
            pending: Vec::new(),
            open: None,
        })
    }

    /// The next window to render, when `available` frames exist. `closed` says
    /// that there will be no more; until then a window waits for all of its
    /// frames. `None` means nothing to render now, and once the source is
    /// closed that [`Self::finish`] is next.
    ///
    /// # Errors
    ///
    /// While the previous window is not complete.
    pub(crate) fn next_window(
        &mut self,
        available: usize,
        closed: bool,
    ) -> Result<Option<TimelineWindow>, String> {
        self.check_complete()?;
        let overlap = (self.config.window_frames - self.config.hop_frames).min(self.covered);
        let start = self.covered - overlap;
        let target = start + self.config.window_frames;
        if available <= self.covered || (!closed && available < target) {
            return Ok(None);
        }
        let frames = start..available.min(target);
        let last = closed && frames.end == available;
        let scale = self.config.samples_per_frame * self.config.channels;
        let length = frames.len() * scale;
        let kept = if last {
            0
        } else {
            self.config.window_frames - self.config.hop_frames
        };
        self.covered = frames.end;
        self.open = Some(Open {
            length,
            received: 0,
            stable: length - kept * scale,
            fade: self.pending.len() / self.config.channels,
            tail: Vec::new(),
        });
        Ok(Some(TimelineWindow {
            frames,
            overlap,
            last,
        }))
    }

    /// Take the next piece of the open window's audio, interleaved and not
    /// empty. `start_sample` is its position in the whole signal, per channel;
    /// a window's audio starts at its first frame, which is
    /// [`Self::published`]. Returns what became final, possibly nothing.
    ///
    /// # Errors
    ///
    /// For a piece that does not continue the last one, does not fit the
    /// window, or has no window.
    pub(crate) fn accept(
        &mut self,
        start_sample: usize,
        mut piece: Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        let channels = self.config.channels;
        let open = self.open.as_mut().ok_or("no window is open")?;
        let expected = self.published + open.tail.len() / channels;
        if start_sample != expected {
            return Err(format!(
                "a piece starts at sample {start_sample} instead of {expected}"
            ));
        }
        let left = open.length - open.received;
        if piece.is_empty() || !piece.len().is_multiple_of(channels) || piece.len() > left {
            return Err(format!(
                "a piece of {} values in {channels} channels does not fit the window's last {left}",
                piece.len()
            ));
        }
        let old = self.pending.get(open.received..).unwrap_or_default();
        for (index, (new, old)) in piece.iter_mut().zip(old).enumerate() {
            let weight = fade_in((open.received + index) / channels, open.fade);
            *new = (1.0 - weight) * old + weight * *new;
        }
        let stable = open.stable.saturating_sub(open.received).min(piece.len());
        open.received += piece.len();
        open.tail.extend_from_slice(&piece[stable..]);
        piece.truncate(stable);
        self.published += stable / channels;
        if open.received == open.length {
            self.pending = std::mem::take(&mut open.tail);
            self.open = None;
        }
        Ok(piece)
    }

    /// Everything that was still waiting for a next window. Call it when
    /// [`Self::next_window`] returns `None` for a closed source: a signal that
    /// ends exactly on a window has its last samples here.
    ///
    /// # Errors
    ///
    /// While the last window is not complete.
    pub(crate) fn finish(&mut self) -> Result<Vec<f32>, String> {
        self.check_complete()?;
        let rest = std::mem::take(&mut self.pending);
        self.published += rest.len() / self.config.channels;
        Ok(rest)
    }

    /// Samples per channel given out so far.
    pub(crate) fn published(&self) -> usize {
        self.published
    }

    fn check_complete(&self) -> Result<(), String> {
        match &self.open {
            Some(open) => Err(format!(
                "the open window has {} of {} values",
                open.received, open.length
            )),
            None => Ok(()),
        }
    }
}

/// Weight of the new window at `index` of `length`: `linspace(0, 1, length)`
/// as NumPy rounds it to 32 bits.
fn fade_in(index: usize, length: usize) -> f32 {
    match length {
        0 | 1 => 0.0,
        _ if index + 1 == length => 1.0,
        _ => (index as f64 * (1.0 / (length - 1) as f64)) as f32,
    }
}

#[cfg(test)]
#[path = "crossfade_timeline_tests.rs"]
mod tests;
