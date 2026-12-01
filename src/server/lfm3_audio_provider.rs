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

//! Speech-to-text and text-to-speech [`AudioModelProvider`] backed by one
//! LFM3-Audio checkpoint.
//!
//! Both directions run the same interleaved slot loop: transcription forces the
//! text mode, synthesis forces the audio mode. The model and its tokenizer are
//! loaded and evaluated on the [`AudioWorker`] thread, so the provider itself
//! holds no MLX handles and is `Send + Sync`.

use std::path::Path;
use std::time::Duration;

use crate::audio::lfm3_audio::config::SAMPLE_RATE;
use crate::audio::lfm3_audio::features::extract_features;
use crate::audio::lfm3_audio::sampler::TextSampling;
use crate::audio::lfm3_audio::{
    Slot, SlotMedia, SlotOptions, SpeechMode, SpeechModel, stream_slots,
};
use crate::audio::load_wav_from_bytes;
use crate::server::ChatTemplateKwargs;
use crate::server::audio_model::{
    AudioModelError, AudioModelKind, AudioModelProvider, AudioSynthesizeInput,
    AudioSynthesizeOutput, AudioTranscribeInput, AudioTranscribeOutput,
};
use crate::server::audio_worker::{AudioEngine, AudioWorker};
use crate::tokenizer::{MlxcelTokenizer, load_tokenizer};

/// Default system prompt for the transcription direction.
pub const ASR_SYSTEM_PROMPT: &str = "Perform ASR.";
/// Default system prompt for the synthesis direction.
pub const TTS_SYSTEM_PROMPT: &str = "Perform TTS in American English using a female voice.";
/// Slots generated at most for one transcription.
const ASR_MAX_SLOTS: usize = 1024;
/// Slots generated at most for one synthesis (80 ms each).
const TTS_MAX_SLOTS: usize = 2048;

/// Provider for both speech directions of one LFM3-Audio checkpoint.
pub struct Lfm3AudioProvider {
    worker: AudioWorker,
}

impl Lfm3AudioProvider {
    /// Spawn the LFM3-Audio worker and load the checkpoint on it.
    pub fn load(
        model_path: &Path,
        queue_depth: usize,
        request_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let model_path = model_path.to_path_buf();
        let worker = AudioWorker::spawn("lfm3-audio", queue_depth, request_timeout, move || {
            let engine = Lfm3AudioEngine::load(&model_path)?;
            Ok(engine)
        })?;
        Ok(Self { worker })
    }
}

impl AudioModelProvider for Lfm3AudioProvider {
    fn supports(&self, _kind: AudioModelKind) -> bool {
        true
    }

    fn transcribe(
        &self,
        input: AudioTranscribeInput,
    ) -> Result<AudioTranscribeOutput, AudioModelError> {
        self.worker.transcribe(input)
    }

    fn synthesize(
        &self,
        input: AudioSynthesizeInput,
    ) -> Result<AudioSynthesizeOutput, AudioModelError> {
        self.worker.synthesize(input)
    }

    fn shutdown_and_wait(&self, timeout: Duration) -> anyhow::Result<()> {
        self.worker.shutdown_and_wait(timeout)
    }
}

/// LFM3-Audio on the worker thread.
struct Lfm3AudioEngine {
    model: SpeechModel,
    tokenizer: MlxcelTokenizer,
    template: Option<crate::server::chat_template::ChatTemplateProcessor>,
}

impl Lfm3AudioEngine {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("model path is not UTF-8"))?;
        let model = SpeechModel::load(path_str).map_err(anyhow::Error::msg)?;
        let tokenizer = load_tokenizer(path)?;
        let template = crate::server::chat_front::load_model_chat_template(path, &tokenizer);
        Ok(Self {
            model,
            tokenizer,
            template,
        })
    }

    /// Render the system + user turn into token ids. `audio` inserts one
    /// `<|audio|>` content item into the user turn.
    fn render(&self, system: &str, user: &str, audio: bool) -> Result<Vec<i32>, AudioModelError> {
        let messages = if audio {
            serde_json::json!([
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "audio"},
                ]},
            ])
        } else {
            serde_json::json!([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ])
        };
        let prompt = match &self.template {
            Some(template) => template
                .apply_raw_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
                .map_err(|e| AudioModelError::Inference(format!("chat template failed: {e}")))?,
            None => fallback_prompt(system, user, audio),
        };
        // The checkpoint template starts with the BOS token string, so adding
        // special tokens again would duplicate it.
        let add_special = !self.tokenizer.prompt_carries_bos(&prompt);
        let ids = self
            .tokenizer
            .encode(&prompt, add_special)
            .map_err(|e| AudioModelError::Inference(format!("tokenize failed: {e}")))?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    fn text_slots(&self, ids: Vec<i32>, media: SlotMedia) -> Result<String, AudioModelError> {
        let options = SlotOptions {
            max_slots: ASR_MAX_SLOTS,
            mode: Some(SpeechMode::Text),
            text: TextSampling::default(),
            ..SlotOptions::default()
        };
        let mut tokens = Vec::new();
        for slot in
            stream_slots(&self.model, ids, media, options).map_err(AudioModelError::Inference)?
        {
            if let Slot::Text(token) = slot {
                tokens.push(token as u32);
            }
        }
        self.tokenizer
            .decode(&tokens, true)
            .map(|text| text.trim().to_string())
            .map_err(|e| AudioModelError::Inference(format!("decode failed: {e}")))
    }

    fn speech_slots(&self, ids: Vec<i32>) -> Result<AudioSynthesizeOutput, AudioModelError> {
        let options = SlotOptions {
            max_slots: TTS_MAX_SLOTS,
            mode: Some(SpeechMode::Audio),
            audio: self.model.audio_sampling(),
            ..SlotOptions::default()
        };
        let eos_code = self.model.config().audio_eos_code;
        let mut frames = Vec::new();
        for slot in stream_slots(&self.model, ids, SlotMedia::default(), options)
            .map_err(AudioModelError::Inference)?
        {
            if let Slot::Frame(codes) = slot
                && codes[0] != eos_code
            {
                frames.push(codes);
            }
        }
        let (samples, sample_rate) = self
            .model
            .decode_frames(&frames)
            .map_err(AudioModelError::Inference)?;
        Ok(AudioSynthesizeOutput {
            samples,
            sample_rate,
            channels: 1,
        })
    }
}

impl AudioEngine for Lfm3AudioEngine {
    fn transcribe(
        &mut self,
        input: AudioTranscribeInput,
    ) -> Result<AudioTranscribeOutput, AudioModelError> {
        let (samples, sample_rate) = load_wav_from_bytes(&input.audio)
            .map_err(|e| AudioModelError::Inference(format!("WAV decode failed: {e}")))?;
        let samples = crate::audio::whisper_mel::resample_to_16k(&samples, sample_rate);
        let duration_seconds = samples.len() as f32 / SAMPLE_RATE as f32;
        let (features, lengths, max_frames) = extract_features(&[samples]);
        let features = mlxcel_core::from_slice_f32(&features, &[1, 128, max_frames as i32]);
        let media = SlotMedia {
            audio_features: Some(features),
            feature_lengths: lengths,
            audio_out_codes: None,
        };

        let language = input.language.clone();
        let system = language
            .as_deref()
            .map(|language| format!("Perform ASR in {language}."))
            .unwrap_or_else(|| ASR_SYSTEM_PROMPT.to_string());
        let ids = self.render(&system, "", true)?;
        let text = self.text_slots(ids, media)?;
        Ok(AudioTranscribeOutput {
            text,
            language,
            duration_seconds: Some(duration_seconds),
            segments: Vec::new(),
        })
    }

    fn synthesize(
        &mut self,
        input: AudioSynthesizeInput,
    ) -> Result<AudioSynthesizeOutput, AudioModelError> {
        let system = input
            .voice
            .as_deref()
            .map(|voice| format!("Perform TTS in {voice}."))
            .unwrap_or_else(|| TTS_SYSTEM_PROMPT.to_string());
        let ids = self.render(&system, &input.input, false)?;
        self.speech_slots(ids)
    }
}

/// ChatML fallback for a checkpoint without `chat_template.jinja`.
fn fallback_prompt(system: &str, user: &str, audio: bool) -> String {
    let audio = if audio { "<|audio|>" } else { "" };
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}{audio}<|im_end|>\n<|im_start|>assistant\n"
    )
}
