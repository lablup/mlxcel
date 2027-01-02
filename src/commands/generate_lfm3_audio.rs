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

//! `mlxcel generate` support for LFM3-Audio: the text + speech slot loop behind
//! `--output-audio`, and the audio-conditioned prompt embeddings for the
//! text-only path (ASR and audio questions).

use std::path::Path;

use anyhow::{Result, anyhow};
use mlxcel::LoadedModel;
use mlxcel::audio::lfm3_audio::features::extract_features;
use mlxcel::audio::lfm3_audio::sampler::{AudioSampling, TextSampling};
use mlxcel::audio::lfm3_audio::{
    Slot, SlotMedia, SlotModel, SlotOptions, SpeechMode, stream_slots,
};

use crate::GenerateArgs;
use crate::MlxcelTokenizer;

/// Load a clip as 16 kHz mono samples and its log-mel features.
fn load_media(path: &Path) -> Result<SlotMedia> {
    let (samples, sample_rate) = mlxcel::audio::feature_extractor::load_wav_file(path)
        .map_err(|e| anyhow!("Failed to read audio {}: {e}", path.display()))?;
    let samples = mlxcel::audio::whisper_mel::resample_to_16k(&samples, sample_rate);
    let (features, lengths, max_frames) = extract_features(&[samples]);
    let tensor = mlxcel_core::from_slice_f32(&features, &[1, 128, max_frames as i32]);
    Ok(SlotMedia {
        audio_features: Some(tensor),
        feature_lengths: lengths,
        audio_out_codes: None,
    })
}

/// Build the audio-conditioned prompt embeddings for the text-only path: expands
/// `<|audio|>`, scatters the projected encoder rows, and rewrites
/// `prompt_tokens` to the expanded ids.
pub(crate) fn prepare_text_with_audio(
    model: &LoadedModel,
    args: &GenerateArgs,
    prompt_tokens: &mut Vec<i32>,
) -> Result<Option<mlxcel::vision::merge::InputEmbeddings>> {
    let LoadedModel::Lfm3Audio(audio_model) = model else {
        return Ok(None);
    };
    let Some(path) = args.generation.audio.as_deref() else {
        return Ok(None);
    };
    let media = load_media(path)?;
    let (ids, embeds) = audio_model
        .prepare_inputs(prompt_tokens, &media)
        .map_err(anyhow::Error::msg)?;
    *prompt_tokens = ids;
    Ok(Some(mlxcel::vision::merge::InputEmbeddings {
        inputs_embeds: embeds,
        attention_mask_4d: None,
    }))
}

/// The `--output-audio` path: drive the slot loop, print the text, decode the
/// speech frames and write a 24 kHz WAV.
pub(crate) fn run_speech_generation(
    model: &LoadedModel,
    args: &GenerateArgs,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
) -> Result<()> {
    match model {
        LoadedModel::Lfm3Audio(audio_model) => run_speech_loop(
            audio_model,
            audio_model.config.audio_eos_code,
            AudioSampling::default(),
            |frames| audio_model.decode_frames(frames),
            args,
            tokenizer,
            prompt_tokens,
        ),
        LoadedModel::Lfm3Omni(omni_model) => run_speech_loop(
            omni_model,
            omni_model.config.audio.audio_eos_code,
            omni_model.audio_sampling(),
            |frames| omni_model.audio.decode_frames(frames),
            args,
            tokenizer,
            prompt_tokens,
        ),
        _ => anyhow::bail!(
            "--output-audio for this family expects a speech-output model (Qwen3-Omni, \
             LFM3-Audio or LFM3-Omni)"
        ),
    }
}

fn run_speech_loop<M, D>(
    audio_model: &M,
    eos_code: i32,
    audio_sampling: AudioSampling,
    decode_frames: D,
    args: &GenerateArgs,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
) -> Result<()>
where
    M: SlotModel,
    D: Fn(&[[i32; 12]]) -> std::result::Result<(Vec<f32>, u32), String>,
{
    let mode = match args.generation.speech_mode {
        crate::SpeechModeArg::Auto => None,
        crate::SpeechModeArg::Audio => Some(SpeechMode::Audio),
        crate::SpeechModeArg::Interleaved => Some(SpeechMode::Interleaved),
        crate::SpeechModeArg::Text => {
            anyhow::bail!(
                "--speech-mode text with --output-audio writes no speech; drop one of the flags"
            )
        }
    };
    let wav_path = args
        .generation
        .output_audio
        .as_ref()
        .ok_or_else(|| anyhow!("--output-audio requires a WAV path"))?;

    let media = match args.generation.audio.as_deref() {
        Some(path) => load_media(path)?,
        None => SlotMedia::default(),
    };

    let max_slots = if args.generation.max_tokens == mlxcel::cli::max_tokens::UNLIMITED_MAX_TOKENS {
        2048
    } else {
        args.generation.max_tokens
    };
    let options = SlotOptions {
        max_slots,
        mode,
        text: text_sampling(args),
        audio: audio_sampling,
        ..SlotOptions::default()
    };

    let mut tokens = Vec::new();
    let mut frames = Vec::new();
    for slot in stream_slots(audio_model, prompt_tokens.to_vec(), media, options)
        .map_err(anyhow::Error::msg)?
    {
        match slot {
            Slot::Text(token) => tokens.push(token),
            Slot::Frame(codes) => {
                if codes[0] != eos_code {
                    frames.push(codes);
                }
            }
        }
    }

    let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
    let text = tokenizer.decode(&ids, true).unwrap_or_default();
    println!("{}", text.trim());

    let (samples, sample_rate) = decode_frames(&frames).map_err(anyhow::Error::msg)?;
    if samples.is_empty() {
        mlxcel::cli_status!(
            "[Speech] the answer produced no speech frames; writing an empty {} Hz WAV",
            sample_rate
        );
    } else {
        mlxcel::cli_status!(
            "[Speech] {} frames = {:.2}s at {} Hz",
            frames.len(),
            samples.len() as f64 / f64::from(sample_rate),
            sample_rate
        );
    }
    let wav = mlxcel::audio::encode_wav_pcm16(&samples, sample_rate, 1);
    std::fs::write(wav_path, wav)
        .map_err(|e| anyhow!("Failed to write WAV {}: {e}", wav_path.display()))?;
    Ok(())
}

fn text_sampling(args: &GenerateArgs) -> TextSampling {
    let sampling = &args.sampling;
    TextSampling {
        temperature: (sampling.temp > 0.0).then_some(sampling.temp),
        top_k: (sampling.top_k > 0).then_some(sampling.top_k as usize),
        top_p: (sampling.top_p < 1.0).then_some(sampling.top_p),
        min_p: (sampling.min_p > 0.0).then_some(sampling.min_p),
        repetition_penalty: (sampling.repetition_penalty != 1.0)
            .then_some(sampling.repetition_penalty),
    }
}
