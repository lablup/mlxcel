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

//! The mode machine, driven by a scripted logits source.

use super::*;
use crate::audio::lfm3_audio::sampler::AudioSampling;
use mlxcel_core::UniquePtr;
use std::cell::RefCell;
use std::collections::VecDeque;

const AUDIO: i32 = 10;
const MIXED: i32 = 11;
const TEXT_END: i32 = 12;
const AUDIO_TOKEN: i32 = 13;
const AUDIO_OUT: i32 = 14;
const EOS: i32 = 99;
const AUDIO_EOS: i32 = 200;

struct Scripted {
    tokens: RefCell<VecDeque<i32>>,
    frames: RefCell<VecDeque<[i32; 12]>>,
    vocab: i32,
}

impl Scripted {
    fn new(tokens: Vec<i32>, frames: Vec<[i32; 12]>) -> Self {
        Self {
            tokens: RefCell::new(tokens.into()),
            frames: RefCell::new(frames.into()),
            vocab: 256,
        }
    }
}

fn config() -> SlotConfig {
    SlotConfig {
        audio_token_id: AUDIO_TOKEN,
        audio_out_token_id: AUDIO_OUT,
        audio_start_token_id: AUDIO,
        text_end_token_id: TEXT_END,
        mixed_start_token_id: MIXED,
        audio_eos_code: AUDIO_EOS,
        codebooks: 12,
        interleaved_n_text: 6,
        interleaved_n_audio: 12,
        eos_token_ids: vec![EOS],
    }
}

fn dummy() -> UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::zeros(&[1, 1, 1], mlxcel_core::dtype::FLOAT32)
}

impl SlotModel for Scripted {
    fn slot_config(&self) -> SlotConfig {
        config()
    }

    fn embed_prompt(
        &self,
        ids: &[i32],
        _media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<mlxcel_core::MlxArray>), String> {
        Ok((ids.to_vec(), dummy()))
    }

    fn forward_hidden(&self, _embeds: &mlxcel_core::MlxArray) -> UniquePtr<mlxcel_core::MlxArray> {
        dummy()
    }

    fn text_logits(&self, _hidden: &mlxcel_core::MlxArray) -> UniquePtr<mlxcel_core::MlxArray> {
        let token = self.tokens.borrow_mut().pop_front().unwrap_or(EOS);
        let mut row = vec![-10.0f32; self.vocab as usize];
        row[token as usize] = 10.0;
        mlxcel_core::from_slice_f32(&row, &[1, self.vocab])
    }

    fn frame_codes(
        &self,
        _hidden: &mlxcel_core::MlxArray,
        _audio: &AudioSampling,
        _order: &[usize; 12],
        _history: Option<&mlxcel_core::MlxArray>,
    ) -> [i32; 12] {
        self.frames
            .borrow_mut()
            .pop_front()
            .unwrap_or([AUDIO_EOS; 12])
    }

    fn text_embed(&self, _token: i32) -> UniquePtr<mlxcel_core::MlxArray> {
        dummy()
    }

    fn frame_embed(&self, _codes: &[i32; 12]) -> UniquePtr<mlxcel_core::MlxArray> {
        dummy()
    }
}

fn run(model: Scripted, ids: Vec<i32>, options: SlotOptions, take: usize) -> Vec<Slot> {
    stream_slots(&model, ids, SlotMedia::default(), options)
        .expect("slot stream")
        .take(take)
        .collect()
}

#[test]
fn audio_start_switches_to_speech_until_the_end_of_speech_frame() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Scripted::new(vec![AUDIO, TEXT_END], vec![[5; 12], [AUDIO_EOS; 12]]);
    let slots = run(model, vec![1, 2, 3], SlotOptions::default(), 8);
    assert_eq!(slots[0], Slot::Text(AUDIO));
    assert_eq!(slots[1], Slot::Frame([5; 12]));
    assert_eq!(slots[2], Slot::Frame([AUDIO_EOS; 12]));
    assert_eq!(slots[3], Slot::Text(TEXT_END));
    assert_eq!(
        slots.len(),
        4,
        "text_end outside interleaving ends the turn"
    );
}

#[test]
fn mixed_start_alternates_six_text_tokens_and_twelve_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let frames: Vec<[i32; 12]> = (0..12).map(|i| [i; 12]).collect();
    let tokens = vec![MIXED, 50, 50, 50, 50, 50, 50];
    let model = Scripted::new(tokens, frames);
    let slots = run(model, vec![1, 2, 3], SlotOptions::default(), 20);
    assert_eq!(slots[0], Slot::Text(MIXED));
    for slot in &slots[1..7] {
        assert_eq!(*slot, Slot::Text(50));
    }
    for (i, slot) in slots[7..19].iter().enumerate() {
        assert_eq!(*slot, Slot::Frame([i as i32; 12]));
    }
}

#[test]
fn text_end_inside_interleaving_ends_only_the_text_half() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Scripted::new(vec![TEXT_END], vec![[AUDIO_EOS; 12]]);
    let options = SlotOptions {
        mode: Some(SpeechMode::Interleaved),
        ..SlotOptions::default()
    };
    let slots = run(model, vec![1, 2, 3], options, 4);
    assert_eq!(slots[0], Slot::Text(TEXT_END));
    assert_eq!(slots[1], Slot::Frame([AUDIO_EOS; 12]));
}

#[test]
fn an_end_of_speech_frame_as_the_first_frame_returns_to_text() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Scripted::new(vec![TEXT_END], vec![[AUDIO_EOS; 12]]);
    let options = SlotOptions {
        mode: Some(SpeechMode::Audio),
        ..SlotOptions::default()
    };
    let slots = run(model, vec![1, 2, 3], options, 4);
    assert_eq!(slots[0], Slot::Frame([AUDIO_EOS; 12]));
    assert_eq!(slots[1], Slot::Text(TEXT_END));
}

#[test]
fn eos_ends_the_turn() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Scripted::new(vec![EOS], vec![]);
    let slots = run(model, vec![1, 2, 3], SlotOptions::default(), 4);
    assert_eq!(slots, vec![Slot::Text(EOS)]);
}
