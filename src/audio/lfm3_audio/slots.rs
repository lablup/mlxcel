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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/lfm3_audio.py`), MIT
// project; see NOTICE.

//! The single sampling loop that interleaves text tokens and speech frames.
//!
//! It is generic over [`SlotModel`] so the mode machine can be driven by a
//! scripted logits source in tests. The real model supplies the backbone, depth
//! decoder and codebook table through its [`SlotModel`] implementation.

use std::collections::VecDeque;

use mlxcel_core::UniquePtr;

use super::config::Lfm3AudioConfig;

/// Text, speech, or the 6-text/12-frame alternation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechMode {
    Text,
    Audio,
    Interleaved,
}

/// One generated slot: a text token or a speech frame of 12 codebook codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Text(i32),
    Frame([i32; 12]),
}

/// The speech conditioning of one prompt: precomputed log-mel features, valid
/// frame counts per clip, and optional prior speech as `[frames, 12]` codes.
#[derive(Default)]
pub struct SlotMedia {
    /// `[B, 128, T]` features as the log-mel front end emits them.
    pub audio_features: Option<UniquePtr<mlxcel_core::MlxArray>>,
    /// Valid feature frames per clip (the front end's `num_frames`).
    pub feature_lengths: Vec<usize>,
    /// Prior speech, one `[frames, 12]` clip.
    pub audio_out_codes: Option<UniquePtr<mlxcel_core::MlxArray>>,
}

/// One slot-loop configuration.
#[derive(Debug, Clone)]
pub struct SlotOptions {
    /// Slots (a text token or one 80 ms frame) to generate at most.
    pub max_slots: usize,
    /// `None` lets the model open speech itself; an explicit mode appends its marker.
    pub mode: Option<SpeechMode>,
    pub text: super::sampler::TextSampling,
    pub audio: super::sampler::AudioSampling,
    pub suppress_mixed: bool,
    pub suppress_audio_out: bool,
    /// A fixed MaskGIT reveal order per frame, so parity tests are deterministic.
    pub frame_order: Option<Vec<[usize; 12]>>,
    pub seed: u64,
}

impl Default for SlotOptions {
    fn default() -> Self {
        Self {
            max_slots: 2048,
            mode: None,
            text: super::sampler::TextSampling::default(),
            audio: super::sampler::AudioSampling::default(),
            suppress_mixed: false,
            suppress_audio_out: false,
            frame_order: None,
            seed: 0,
        }
    }
}

/// The token ids and interleaving counters the slot loop needs, split out of
/// [`Lfm3AudioConfig`] so a scripted test model can supply them directly.
#[derive(Debug, Clone)]
pub struct SlotConfig {
    pub audio_token_id: i32,
    pub audio_out_token_id: i32,
    pub audio_start_token_id: i32,
    pub text_end_token_id: i32,
    pub mixed_start_token_id: i32,
    pub audio_eos_code: i32,
    pub codebooks: usize,
    pub interleaved_n_text: usize,
    pub interleaved_n_audio: usize,
    pub eos_token_ids: Vec<i32>,
}

impl From<&Lfm3AudioConfig> for SlotConfig {
    fn from(config: &Lfm3AudioConfig) -> Self {
        Self {
            audio_token_id: config.audio_token_id,
            audio_out_token_id: config.audio_out_token_id,
            audio_start_token_id: config.audio_start_token_id,
            text_end_token_id: config.text_end_token_id,
            mixed_start_token_id: config.mixed_start_token_id,
            audio_eos_code: config.audio_eos_code,
            codebooks: config.codebooks,
            interleaved_n_text: config.interleaved_n_text,
            interleaved_n_audio: config.interleaved_n_audio,
            eos_token_ids: config.eos_token_ids.clone(),
        }
    }
}

/// The model primitives the slot loop drives.
pub trait SlotModel {
    fn slot_config(&self) -> SlotConfig;
    fn embed_prompt(
        &self,
        ids: &[i32],
        media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<mlxcel_core::MlxArray>), String>;
    fn forward_hidden(&self, embeds: &mlxcel_core::MlxArray) -> UniquePtr<mlxcel_core::MlxArray>;
    fn text_logits(&self, hidden: &mlxcel_core::MlxArray) -> UniquePtr<mlxcel_core::MlxArray>;
    fn frame_codes(
        &self,
        hidden: &mlxcel_core::MlxArray,
        audio: &super::sampler::AudioSampling,
        order: &[usize; 12],
        history: Option<&mlxcel_core::MlxArray>,
    ) -> [i32; 12];
    fn text_embed(&self, token: i32) -> UniquePtr<mlxcel_core::MlxArray>;
    fn frame_embed(&self, codes: &[i32; 12]) -> UniquePtr<mlxcel_core::MlxArray>;
}

/// One generated slot sequence.
pub struct SlotStream<'a, M: SlotModel> {
    model: &'a M,
    hidden: UniquePtr<mlxcel_core::MlxArray>,
    mode: SpeechMode,
    suppress: Vec<i32>,
    eos: Vec<i32>,
    text_history: VecDeque<i32>,
    audio_history: VecDeque<[i32; 12]>,
    slots_left: usize,
    frame: usize,
    speaking: bool,
    text_done: bool,
    step: usize,
    max_slots: usize,
    finished: bool,
    frame_order: Option<Vec<[usize; 12]>>,
    seed: u64,
    text: super::sampler::TextSampling,
    audio: super::sampler::AudioSampling,
}

/// Build the slot stream for one prompt: prefill, infer or append the mode, then
/// yield one slot at a time.
pub fn stream_slots<'a, M: SlotModel>(
    model: &'a M,
    mut prompt_ids: Vec<i32>,
    media: SlotMedia,
    options: SlotOptions,
) -> Result<SlotStream<'a, M>, String> {
    let config = model.slot_config();
    let mode = match options.mode {
        Some(SpeechMode::Audio) => {
            if prompt_ids.last() != Some(&config.audio_start_token_id) {
                prompt_ids.push(config.audio_start_token_id);
            }
            SpeechMode::Audio
        }
        Some(SpeechMode::Interleaved) => {
            if prompt_ids.last() != Some(&config.mixed_start_token_id) {
                prompt_ids.push(config.mixed_start_token_id);
            }
            SpeechMode::Interleaved
        }
        Some(SpeechMode::Text) => SpeechMode::Text,
        None => infer_mode(&config, &prompt_ids, media.audio_out_codes.as_deref()),
    };

    let (_expanded, embeds) = model.embed_prompt(&prompt_ids, &media)?;
    let hidden = model.forward_hidden(&embeds);

    let mut suppress = vec![config.audio_token_id, config.audio_out_token_id];
    if options.suppress_mixed || options.mode == Some(SpeechMode::Text) {
        suppress.push(config.mixed_start_token_id);
    }
    if options.suppress_audio_out || options.mode == Some(SpeechMode::Text) {
        suppress.push(config.audio_start_token_id);
    }

    Ok(SlotStream {
        model,
        hidden,
        mode,
        suppress,
        eos: config.eos_token_ids.clone(),
        text_history: VecDeque::new(),
        audio_history: VecDeque::new(),
        slots_left: config.interleaved_n_text,
        frame: 0,
        speaking: false,
        text_done: false,
        step: 0,
        max_slots: options.max_slots,
        finished: false,
        frame_order: options.frame_order,
        seed: options.seed,
        text: options.text,
        audio: options.audio,
    })
}

fn infer_mode(
    config: &SlotConfig,
    ids: &[i32],
    audio_out_codes: Option<&mlxcel_core::MlxArray>,
) -> SpeechMode {
    match ids.last().copied() {
        Some(last) if last == config.audio_start_token_id || last == config.audio_out_token_id => {
            // A replayed end-of-speech frame resumes the text.
            if let Some(codes) = audio_out_codes
                && last_row_is_eos(codes, config.audio_eos_code, config.codebooks)
            {
                return SpeechMode::Text;
            }
            SpeechMode::Audio
        }
        Some(last) if last == config.mixed_start_token_id => SpeechMode::Interleaved,
        _ => SpeechMode::Text,
    }
}

fn last_row_is_eos(codes: &mlxcel_core::MlxArray, eos_code: i32, codebooks: usize) -> bool {
    let shape = mlxcel_core::array_shape(codes);
    if shape.len() != 2 || shape[1] as usize != codebooks || shape[0] == 0 {
        return false;
    }
    let row = mlxcel_core::slice(codes, &[shape[0] - 1, 0], &[shape[0], shape[1]]);
    mlxcel_core::item_i32(&mlxcel_core::min_all(&row)) == eos_code
        && mlxcel_core::item_i32(&mlxcel_core::max_all(&row)) == eos_code
}

fn history_tensor_1d(history: &VecDeque<i32>) -> Option<UniquePtr<mlxcel_core::MlxArray>> {
    if history.is_empty() {
        return None;
    }
    let values: Vec<i32> = history.iter().copied().collect();
    Some(mlxcel_core::from_slice_i32(&values, &[values.len() as i32]))
}

fn history_tensor_frames(
    history: &VecDeque<[i32; 12]>,
) -> Option<UniquePtr<mlxcel_core::MlxArray>> {
    if history.is_empty() {
        return None;
    }
    let frames = history.len() as i32;
    let mut flat = Vec::with_capacity((frames * 12) as usize);
    for frame in history {
        for &code in frame {
            flat.push(code);
        }
    }
    // `[K, frames]`, as `sample` expects after the reference's swapaxes.
    Some(mlxcel_core::from_slice_i32(&flat, &[12, frames]))
}

impl<M: SlotModel> Iterator for SlotStream<'_, M> {
    type Item = Slot;

    fn next(&mut self) -> Option<Slot> {
        if self.finished {
            return None;
        }
        let config = self.model.slot_config();
        let interleaving = self.mode == SpeechMode::Interleaved;
        let step = self.step;
        self.step += 1;

        let (slot, embed, finished) =
            if self.mode == SpeechMode::Audio || (interleaving && self.speaking) {
                let order = match &self.frame_order {
                    Some(orders) => orders
                        .get(self.frame)
                        .copied()
                        .unwrap_or_else(|| super::sampler::frame_order_for(self.seed, self.frame)),
                    None => super::sampler::frame_order_for(self.seed, self.frame),
                };
                self.frame += 1;
                let history = history_tensor_frames(&self.audio_history);
                let codes =
                    self.model
                        .frame_codes(&self.hidden, &self.audio, &order, history.as_deref());
                let codes = super::depth::normalize_eos(codes, config.audio_eos_code);
                if codes[0] == config.audio_eos_code {
                    self.mode = SpeechMode::Text;
                } else {
                    self.audio_history.push_back(codes);
                }
                (Slot::Frame(codes), self.model.frame_embed(&codes), false)
            } else {
                let history = history_tensor_1d(&self.text_history);
                let logits = self.model.text_logits(&self.hidden);
                let token = super::sampler::read_i32(&super::sampler::sample(
                    &logits,
                    self.text.temperature,
                    self.text.top_k,
                    self.text.top_p,
                    self.text.min_p,
                    self.text.repetition_penalty,
                    history.as_deref(),
                    &self.suppress,
                ))
                .into_iter()
                .next()
                .unwrap_or(0);
                self.text_history.push_back(token);
                let finished = if token == config.text_end_token_id {
                    // Ends an interleaved block's text, else the turn.
                    if interleaving {
                        self.text_done = true;
                        self.speaking = true;
                        false
                    } else {
                        true
                    }
                } else if self.eos.contains(&token) {
                    true
                } else if interleaving {
                    // Markers are plain text inside a block.
                    false
                } else if token == config.audio_start_token_id {
                    self.mode = SpeechMode::Audio;
                    false
                } else if token == config.mixed_start_token_id {
                    self.mode = SpeechMode::Interleaved;
                    self.slots_left = config.interleaved_n_text;
                    self.speaking = false;
                    self.text_done = false;
                    false
                } else {
                    false
                };
                (Slot::Text(token), self.model.text_embed(token), finished)
            };

        if interleaving && !self.text_done {
            self.slots_left -= 1;
            if self.slots_left == 0 {
                self.speaking = !self.speaking;
                self.slots_left = if self.speaking {
                    config.interleaved_n_audio
                } else {
                    config.interleaved_n_text
                };
            }
        }

        if finished || step + 1 >= self.max_slots {
            self.finished = true;
            return Some(slot);
        }
        self.hidden = self.model.forward_hidden(&embed);
        Some(slot)
    }
}

#[cfg(test)]
#[path = "slots_tests.rs"]
mod slots_tests;
