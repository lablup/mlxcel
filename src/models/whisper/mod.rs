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

//! Whisper-style encoder-decoder ASR model.
//!
//! Architecture: a convolutional + transformer audio encoder feeding an
//! autoregressive text decoder whose blocks cross-attend to the encoder output.
//! The decoder is steered by multilingual transcribe/translate task tokens.
//!
//! This first port targets fp16/f32 MLX checkpoints and greedy decoding. The
//! weight loader also accepts the HuggingFace key layout so either export of a
//! checkpoint loads. Quantized MLX exports (the `mlx-community/whisper-*-4bit`
//! and `-8bit` conversions) load too: every projection and the tied token
//! embedding that carries a `.scales` sibling runs through the unified
//! quantized layers, the same way the reference `nn.quantize` class predicate
//! picks them, and the convolutions and positional tables stay dense. Those
//! exports ship the openai/whisper `multilingual.tiktoken` or `gpt2.tiktoken`
//! rank file instead of a `tokenizer.json`; the tokenizer module builds the
//! byte-level BPE from it. Beam search and word-level timestamps are tracked as
//! follow-ups.

mod decoder;
mod decoding;
mod encoder;
pub mod layers;
pub mod tokenizer;

use std::path::Path;

use anyhow::{Result, anyhow};
use serde_json::Value;

use mlxcel_core::weights::WeightMap;

use crate::audio::whisper_mel;
use crate::models::config::QuantizationArgs;

use decoder::TextDecoder;
use encoder::AudioEncoder;
use tokenizer::WhisperTokenizer;

/// Encoder/decoder shape parameters. Mirrors the reference `ModelDimensions`
/// and accepts both the native and HuggingFace config field names.
#[derive(Debug, Clone)]
pub struct WhisperDims {
    pub n_mels: i32,
    pub n_audio_ctx: i32,
    pub n_audio_state: i32,
    pub n_audio_head: i32,
    pub n_audio_layer: i32,
    pub n_vocab: i32,
    pub n_text_ctx: i32,
    pub n_text_state: i32,
    pub n_text_head: i32,
    pub n_text_layer: i32,
}

fn config_i32(config: &Value, keys: &[&str]) -> Option<i32> {
    keys.iter()
        .find_map(|k| config.get(*k).and_then(Value::as_i64))
        .map(|v| v as i32)
}

/// Affine quantization parameters of an MLX Whisper export, read from the
/// `quantization` object of `config.json`.
///
/// mlx-whisper and the mlx-audio converters write `{"group_size": 64, "bits":
/// 4}` (or `8`) there and quantize every `nn.Linear` / `nn.Embedding` whose
/// shapes allow it. The values only matter for modules that actually ship a
/// `.scales` tensor: [`mlxcel_core::layers::UnifiedLinear`] and
/// [`mlxcel_core::layers::UnifiedEmbedding`] fall back to the dense layer for
/// every other prefix, so a dense checkpoint (no `quantization` object) gets
/// MLX's `nn.quantize` defaults and loads exactly as before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WhisperQuantization {
    pub group_size: i32,
    pub bits: i32,
}

impl WhisperQuantization {
    /// What a checkpoint without a `quantization` object gets: MLX's own
    /// `nn.quantize` defaults. Inert for a dense checkpoint, which has no
    /// `.scales` tensor for the unified layers to pick up.
    pub(crate) const DENSE: Self = Self {
        group_size: 64,
        bits: 4,
    };

    /// The `quantization` object of `config.json`, if it declares one: absent
    /// and `null` both mean a dense checkpoint. [`Self::from_config`] reads
    /// this block, and [`WhisperModel::load`] keys the bf16 -> f16 policy on
    /// it, so the two never disagree about whether a checkpoint is quantized.
    fn declared_block(config: &Value) -> Option<&Value> {
        config.get("quantization").filter(|q| !q.is_null())
    }

    /// Read the `quantization` object of a (sanitized) `config.json` through
    /// the shared [`QuantizationArgs`] spelling of the MLX block.
    ///
    /// An absent object, or an absent field, falls back to [`Self::DENSE`].
    /// A field that is not an integer that fits in `i32`, or that is out of
    /// the range MLX can pack, is an error: the unified layers take the
    /// declared group size on trust, so silently substituting a default would
    /// dequantize the whole model on the wrong stride instead of failing the
    /// load. A declared `mode` must be affine, the only scheme the MLX Whisper
    /// converters write; the unified layers would otherwise infer a
    /// block-float layout the reference loader never builds for this family.
    pub(crate) fn from_config(config: &Value) -> Result<Self> {
        let Some(quant) = Self::declared_block(config) else {
            return Ok(Self::DENSE);
        };
        let args: QuantizationArgs = serde_json::from_value(quant.clone()).map_err(|e| {
            anyhow!("Whisper config.json `quantization` block {quant} is malformed: {e}")
        })?;
        let (group_size, bits) = (args.get_group_size(), args.get_bits());
        mlxcel_core::layers::validate_quantization_params(group_size, bits)
            .map_err(|e| anyhow!("Whisper {e}"))?;
        let mode = args.get_mode().map_err(|e| anyhow!("Whisper {e}"))?;
        if mode != "affine" {
            return Err(anyhow!(
                "Whisper quantization.mode {mode:?} is not supported; MLX Whisper exports are \
                 affine (group_size/bits with .scales and .biases)"
            ));
        }
        Ok(Self { group_size, bits })
    }
}

/// Compute dtype of a loaded Whisper checkpoint: the dtype of the token
/// embedding table, or of its `.scales` plane when the table is packed.
///
/// The encoder casts the mel spectrogram to this dtype and the decoder builds
/// its causal mask in it. A quantized export stores the table as packed
/// `uint32` words, which would make every activation an integer tensor, so the
/// scales (written in the checkpoint's float dtype, `float16` for every
/// mlx-community conversion) stand in for it. Falls back to `float16`, the
/// dtype the reference transcribes in, when neither tensor is present.
fn checkpoint_dtype(weights: &WeightMap) -> i32 {
    let is_float = |dtype: i32| {
        dtype == mlxcel_core::dtype::FLOAT16
            || dtype == mlxcel_core::dtype::BFLOAT16
            || dtype == mlxcel_core::dtype::FLOAT32
    };
    [
        "decoder.token_embedding.weight",
        "decoder.token_embedding.scales",
    ]
    .into_iter()
    .filter_map(|key| weights.get(key).map(|w| mlxcel_core::array_dtype(w)))
    .find(|&dtype| is_float(dtype))
    .unwrap_or(mlxcel_core::dtype::FLOAT16)
}

impl WhisperDims {
    /// Parse from a (sanitized) `config.json` value, accepting native MLX field
    /// names or the HuggingFace `WhisperConfig` names.
    pub fn from_config(config: &Value) -> Result<Self> {
        let require = |keys: &[&str]| -> Result<i32> {
            config_i32(config, keys)
                .ok_or_else(|| anyhow!("Whisper config missing field(s): {keys:?}"))
        };
        let n_audio_state = require(&["n_audio_state", "d_model"])?;
        let n_text_state =
            config_i32(config, &["n_text_state", "d_model"]).unwrap_or(n_audio_state);
        Ok(Self {
            n_mels: config_i32(config, &["n_mels", "num_mel_bins"]).unwrap_or(80),
            n_audio_ctx: config_i32(config, &["n_audio_ctx", "max_source_positions"])
                .unwrap_or(1500),
            n_audio_state,
            n_audio_head: require(&["n_audio_head", "encoder_attention_heads"])?,
            n_audio_layer: require(&["n_audio_layer", "encoder_layers"])?,
            n_vocab: require(&["n_vocab", "vocab_size"])?,
            n_text_ctx: config_i32(config, &["n_text_ctx", "max_target_positions"]).unwrap_or(448),
            n_text_state,
            n_text_head: require(&["n_text_head", "decoder_attention_heads"])?,
            n_text_layer: require(&["n_text_layer", "decoder_layers"])?,
        })
    }
}

/// One decoded 30 s window of a Whisper transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperSegment {
    /// Mel-frame offset the window started at. Convert to seconds with
    /// `seek * WHISPER_HOP_LENGTH / WHISPER_SAMPLE_RATE`.
    pub seek: usize,
    /// Decoded text for this window, already trimmed.
    pub text: String,
}

/// Result of [`WhisperModel::transcribe`]: the concatenated transcript plus the
/// per-window segments that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperTranscript {
    /// Concatenated text of every window.
    pub text: String,
    /// Language tag, either supplied by the caller or detected in window one.
    pub language: Option<String>,
    /// Per-window segments in decode order. Empty when the input carried no
    /// mel frames.
    pub segments: Vec<WhisperSegment>,
}

/// Loaded Whisper ASR model: audio encoder, text decoder, and resolved
/// tokenizer. Holds MLX weight handles, so the owning provider serializes
/// access and asserts thread-safety (see `crate::server::whisper_stt`).
pub struct WhisperModel {
    dims: WhisperDims,
    dtype: i32,
    encoder: AudioEncoder,
    decoder: TextDecoder,
    tokenizer: WhisperTokenizer,
}

impl WhisperModel {
    /// Load a Whisper checkpoint directory (config.json + safetensors +
    /// tokenizer.json, or the openai/whisper `multilingual.tiktoken` /
    /// `gpt2.tiktoken` rank file the MLX exports ship instead).
    pub fn load(model_path: &Path) -> Result<Self> {
        let config = read_config(model_path)?;
        let dims = WhisperDims::from_config(&config)?;
        let quant = WhisperQuantization::from_config(&config)?;

        let mut weights = mlxcel_core::weights::load_weights_from_dir(model_path)
            .map_err(|e| anyhow!("Failed to load Whisper weights: {e}"))?;
        sanitize_whisper_weights(&mut weights);
        // bf16 -> f16 except on M3 and later for non-quantized weights.
        // A quantized export keeps its tensors as written, like the reference
        // loader, so its scales and dense tensors stay in one dtype. Only a
        // declared MLX `quantization` block counts: `"quantization": null` (or
        // a Hugging Face `quantization_config`, which this loader does not
        // read) leaves a dense checkpoint on the dense policy, as before.
        if WhisperQuantization::declared_block(&config).is_none() && !super::apple_host_keeps_bf16()
        {
            let _ = super::convert_bf16_weights(&mut weights);
        }

        let dtype = checkpoint_dtype(&weights);

        let encoder = AudioEncoder::from_weights(&weights, &dims, dtype, quant)
            .map_err(|e| anyhow!("Failed to build Whisper encoder: {e}"))?;
        let decoder = TextDecoder::from_weights(&weights, &dims, dtype, quant)
            .map_err(|e| anyhow!("Failed to build Whisper decoder: {e}"))?;
        let tokenizer = WhisperTokenizer::from_dir(model_path, dims.n_vocab)?;

        Ok(Self {
            dims,
            dtype,
            encoder,
            decoder,
            tokenizer,
        })
    }

    /// Transcribe (or translate) 16 kHz mono audio.
    ///
    /// Returns the concatenated text and the language code that was used. Audio
    /// longer than 30 s is processed in consecutive 30 s windows.
    ///
    /// Errors if MLX graph evaluation fails. The graph is evaluated through the
    /// fallible [`mlxcel_core::try_eval`] boundary, so an MLX failure (for
    /// example a shape or allocation error) is returned as `Err` instead of
    /// aborting the process with an uncaught C++ exception.
    pub fn transcribe(
        &self,
        audio_16k: &[f32],
        language: Option<&str>,
        translate: bool,
    ) -> Result<WhisperTranscript> {
        let n_mels = self.dims.n_mels as usize;
        // Pad the waveform to a whole number of 30 s windows before the log-mel
        // transform so the silent tail is normalized like trained silence rather
        // than left at a raw 0.0 (see `pad_audio_to_window_multiple`).
        let audio_padded = pad_audio_to_window_multiple(audio_16k);
        let (mel, frames) = whisper_mel::log_mel_spectrogram(&audio_padded, n_mels);
        if frames == 0 {
            return Ok(WhisperTranscript {
                text: String::new(),
                language: language.map(String::from),
                segments: Vec::new(),
            });
        }

        let mut text = String::new();
        let mut used_language: Option<String> = language.map(String::from);
        let mut segments: Vec<WhisperSegment> = Vec::new();
        let mut seek = 0usize;
        while seek < frames {
            let window = padded_window(&mel, frames, n_mels, seek);
            let mel_arr = mlxcel_core::from_slice_f32(
                &window,
                &[1, whisper_mel::WHISPER_N_FRAMES as i32, n_mels as i32],
            );
            let mel_arr = mlxcel_core::astype(&mel_arr, self.dtype);
            let features = self.encoder.forward(&mel_arr);

            let (tokens, detected) = decoding::transcribe_segment(
                &self.decoder,
                &features,
                &self.tokenizer,
                self.dims.n_vocab,
                self.dims.n_text_ctx,
                used_language.as_deref(),
                translate,
            )?;
            if used_language.is_none() {
                used_language = detected;
            }
            let segment_text = self.tokenizer.decode_text(&tokens);
            text.push_str(&segment_text);
            segments.push(WhisperSegment {
                seek,
                text: segment_text.trim().to_string(),
            });
            seek += whisper_mel::WHISPER_N_FRAMES;
        }

        Ok(WhisperTranscript {
            text,
            language: used_language,
            segments,
        })
    }
}

/// Read and parse a Whisper checkpoint's (sanitized) `config.json`.
fn read_config(model_path: &Path) -> Result<Value> {
    let config_path = model_path.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)
        .map_err(|e| anyhow!("Failed to read {config_path:?}: {e}"))?;
    let config_str = super::sanitize_config_json(&config_str);
    serde_json::from_str(&config_str).map_err(|e| anyhow!("Failed to parse Whisper config: {e}"))
}

/// The byte-level BPE of a Whisper checkpoint directory that ships the
/// openai/whisper rank file instead of a `tokenizer.json`, sized by the
/// `n_vocab` its `config.json` declares.
///
/// The server loads a tokenizer from the checkpoint directory before it wires
/// the speech-to-text slot (`/tokenize`, `/detokenize` and the startup
/// missing-tokenizer check read it). The generic `.tiktoken` loader there reads
/// the HunYuan / Kimi K3 rank-file families, refuses the `=` placeholder line
/// of `multilingual.tiktoken`, and would number the Whisper special tokens
/// wrongly even if it did not, so a Whisper directory takes this path instead.
///
/// Used by: `crate::tokenizer::load_tokenizer`
pub(crate) fn rank_file_tokenizer_for_dir(model_path: &Path) -> Result<tokenizers::Tokenizer> {
    let dims = WhisperDims::from_config(&read_config(model_path)?)?;
    tokenizer::rank_file_tokenizer(model_path, dims.n_vocab)
}

/// Pad the waveform with trailing silence (zeros) up to a whole number of 30 s
/// windows.
///
/// The padding is applied to the waveform, before the log-mel transform, so the
/// silent tail flows through `log10` and the global-max clamp and lands at the
/// same normalized log floor as trained silence. Zero-filling the mel frames
/// directly (after normalization) would instead leave the tail at a raw `0.0`, a
/// low-mid value the encoder reads as spurious broadband energy, which can
/// degrade or hallucinate transcriptions of clips shorter than one window (under
/// 30 s) where the padding dominates. An empty input stays empty; the caller
/// short-circuits on zero frames.
fn pad_audio_to_window_multiple(audio: &[f32]) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let windows = audio.len().div_ceil(whisper_mel::WHISPER_N_SAMPLES);
    let target = windows * whisper_mel::WHISPER_N_SAMPLES;
    let mut padded = Vec::with_capacity(target);
    padded.extend_from_slice(audio);
    padded.resize(target, 0.0);
    padded
}

/// Copy one 30 s window of mel frames starting at `seek`. The waveform is padded
/// to a whole number of windows before the log-mel transform (see
/// `pad_audio_to_window_multiple`), so in practice every window is full; the
/// trailing zero-fill here is a safety net for any final-frame remainder. Output
/// is row-major `[N_FRAMES][n_mels]`.
fn padded_window(mel: &[f32], frames: usize, n_mels: usize, seek: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; whisper_mel::WHISPER_N_FRAMES * n_mels];
    let avail = (frames - seek).min(whisper_mel::WHISPER_N_FRAMES);
    for f in 0..avail {
        let src = (seek + f) * n_mels;
        let dst = f * n_mels;
        out[dst..dst + n_mels].copy_from_slice(&mel[src..src + n_mels]);
    }
    out
}

/// Normalize checkpoint weight keys to the native layout used by this port.
///
/// MLX-native checkpoints already use the target keys and pass through
/// unchanged. HuggingFace `WhisperForConditionalGeneration` exports use a
/// different key scheme and a `[out, in, kernel]` Conv1d layout; those are
/// remapped and the conv weights transposed to `[out, kernel, in]`.
fn sanitize_whisper_weights(weights: &mut WeightMap) {
    let is_hf = weights
        .keys()
        .any(|k| k.starts_with("model.") || k.contains("encoder.layers."));
    if !is_hf {
        return;
    }

    // Ordered so more specific patterns are applied before generic ones.
    let key_map: &[(&str, &str)] = &[
        (
            "decoder.embed_positions.weight",
            "decoder.positional_embedding",
        ),
        ("encoder.layer_norm.", "encoder.ln_post."),
        ("decoder.layer_norm.", "decoder.ln."),
        ("encoder.layers.", "encoder.blocks."),
        ("decoder.layers.", "decoder.blocks."),
        (".self_attn_layer_norm.", ".attn_ln."),
        (".final_layer_norm.", ".mlp_ln."),
        (".encoder_attn_layer_norm.", ".cross_attn_ln."),
        (".fc1.", ".mlp1."),
        (".fc2.", ".mlp2."),
        (".self_attn.q_proj.", ".attn.query."),
        (".self_attn.k_proj.", ".attn.key."),
        (".self_attn.v_proj.", ".attn.value."),
        (".self_attn.out_proj.", ".attn.out."),
        (".encoder_attn.q_proj.", ".cross_attn.query."),
        (".encoder_attn.k_proj.", ".cross_attn.key."),
        (".encoder_attn.v_proj.", ".cross_attn.value."),
        (".encoder_attn.out_proj.", ".cross_attn.out."),
        ("decoder.embed_tokens.", "decoder.token_embedding."),
    ];

    let old_keys: Vec<String> = weights.keys().cloned().collect();
    let mut remapped: WeightMap = WeightMap::with_capacity(old_keys.len());
    for key in old_keys {
        let Some(value) = weights.remove(&key) else {
            continue;
        };
        let mut k = key.strip_prefix("model.").unwrap_or(&key).to_string();
        // The encoder sinusoidal positions are recomputed, never loaded.
        if k == "encoder.embed_positions.weight" {
            continue;
        }
        for (from, to) in key_map {
            if k.contains(from) {
                k = k.replace(from, to);
            }
        }
        // HuggingFace Conv1d weights are [out, in, kernel]; MLX wants
        // [out, kernel, in].
        let value = if (k == "encoder.conv1.weight" || k == "encoder.conv2.weight")
            && mlxcel_core::array_ndim(&value) == 3
        {
            mlxcel_core::transpose_axes(&value, &[0, 2, 1])
        } else {
            value
        };
        remapped.insert(k, value);
    }
    *weights = remapped;
}

#[cfg(test)]
mod real_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use mlxcel_core::UniquePtr;
    use serde_json::json;

    #[test]
    fn dims_parse_native_fields() {
        let cfg = json!({
            "n_mels": 80, "n_audio_ctx": 1500, "n_audio_state": 384,
            "n_audio_head": 6, "n_audio_layer": 4, "n_vocab": 51865,
            "n_text_ctx": 448, "n_text_state": 384, "n_text_head": 6, "n_text_layer": 4
        });
        let dims = WhisperDims::from_config(&cfg).unwrap();
        assert_eq!(dims.n_mels, 80);
        assert_eq!(dims.n_audio_layer, 4);
        assert_eq!(dims.n_vocab, 51865);
        assert_eq!(dims.n_text_head, 6);
    }

    #[test]
    fn dims_parse_huggingface_fields() {
        let cfg = json!({
            "num_mel_bins": 128, "max_source_positions": 1500, "d_model": 1280,
            "encoder_attention_heads": 20, "encoder_layers": 32, "vocab_size": 51866,
            "max_target_positions": 448, "decoder_attention_heads": 20, "decoder_layers": 32
        });
        let dims = WhisperDims::from_config(&cfg).unwrap();
        assert_eq!(dims.n_mels, 128);
        assert_eq!(dims.n_audio_state, 1280);
        assert_eq!(dims.n_text_state, 1280);
        assert_eq!(dims.n_audio_layer, 32);
        assert_eq!(dims.n_vocab, 51866);
    }

    #[test]
    fn dims_missing_required_field_errors() {
        let cfg = json!({ "n_mels": 80 });
        assert!(WhisperDims::from_config(&cfg).is_err());
    }

    #[test]
    fn padded_window_zero_pads_short_tail() {
        let n_mels = 2;
        let frames = 3;
        // 3 frames of [1,1],[2,2],[3,3].
        let mel = vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let window = padded_window(&mel, frames, n_mels, 0);
        assert_eq!(window.len(), whisper_mel::WHISPER_N_FRAMES * n_mels);
        assert_eq!(&window[0..6], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        // Everything past the 3 available frames is zero-padded.
        assert!(window[6..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn pad_audio_rounds_up_to_window_multiple() {
        assert!(pad_audio_to_window_multiple(&[]).is_empty());

        let one = pad_audio_to_window_multiple(&vec![0.5f32; 100]);
        assert_eq!(one.len(), whisper_mel::WHISPER_N_SAMPLES);
        assert_eq!(one[0], 0.5);
        assert_eq!(one[100], 0.0);

        let two = pad_audio_to_window_multiple(&vec![0.1f32; whisper_mel::WHISPER_N_SAMPLES + 5]);
        assert_eq!(two.len(), 2 * whisper_mel::WHISPER_N_SAMPLES);
    }

    #[test]
    fn padded_audio_tail_sits_at_log_floor_not_zero() {
        // A short tone padded to a full window must land its silent tail at the
        // normalized log floor (the per-utterance minimum), not 0.0. Feeding 0.0
        // would read as spurious broadband energy to the encoder.
        let mut tone = vec![0.0f32; 8000]; // 0.5 s at 16 kHz
        for (i, s) in tone.iter_mut().enumerate() {
            *s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
        }
        let padded = pad_audio_to_window_multiple(&tone);
        assert_eq!(padded.len(), whisper_mel::WHISPER_N_SAMPLES);

        let (mel, frames) = whisper_mel::log_mel_spectrogram(&padded, 80);
        assert_eq!(frames, whisper_mel::WHISPER_N_FRAMES);

        let global_min = mel.iter().copied().fold(f32::INFINITY, f32::min);
        let last = &mel[(frames - 1) * 80..frames * 80];
        for &v in last {
            assert!(
                (v - global_min).abs() < 1e-3,
                "silent tail frame should sit at the log floor, got {v} vs floor {global_min}"
            );
        }
        assert!(
            global_min < -1e-2,
            "log floor must differ from the 0.0 the buggy mel padding produced, got {global_min}"
        );
    }

    #[test]
    fn window_offsets_advance_by_one_window_and_cover_the_clip() {
        // A 65 s clip pads to three whole windows. The scheduler that emits one
        // segment per window must step `seek` by exactly WHISPER_N_FRAMES so the
        // reported segment offsets stay contiguous and cover the real audio,
        // rather than repeating or skipping a window.
        let samples = (65.0 * whisper_mel::WHISPER_SAMPLE_RATE as f32) as usize;
        let tone = vec![0.1f32; samples];
        let padded = pad_audio_to_window_multiple(&tone);
        assert_eq!(
            padded.len(),
            3 * whisper_mel::WHISPER_N_SAMPLES,
            "65 s must pad up to three 30 s windows"
        );

        let mut seeks = Vec::new();
        let mut seek = 0usize;
        let frames = whisper_mel::WHISPER_N_FRAMES * 3;
        while seek < frames {
            seeks.push(seek);
            seek += whisper_mel::WHISPER_N_FRAMES;
        }
        assert_eq!(
            seeks,
            vec![
                0,
                whisper_mel::WHISPER_N_FRAMES,
                2 * whisper_mel::WHISPER_N_FRAMES
            ]
        );

        // Each window offset converts to the expected wall-clock start.
        let starts: Vec<f32> = seeks
            .iter()
            .map(|&f| {
                (f * whisper_mel::WHISPER_HOP_LENGTH) as f32
                    / whisper_mel::WHISPER_SAMPLE_RATE as f32
            })
            .collect();
        assert_eq!(starts, vec![0.0, 30.0, 60.0]);
    }

    #[test]
    fn quantization_defaults_and_reads_the_mlx_block() {
        let dense = json!({ "n_vocab": 51865 });
        assert_eq!(
            WhisperQuantization::from_config(&dense).unwrap(),
            WhisperQuantization::DENSE
        );
        assert_eq!(
            WhisperQuantization::from_config(&json!({ "quantization": null })).unwrap(),
            WhisperQuantization::DENSE
        );
        let q4 = json!({ "quantization": { "group_size": 64, "bits": 4 } });
        assert_eq!(
            WhisperQuantization::from_config(&q4).unwrap(),
            WhisperQuantization {
                group_size: 64,
                bits: 4
            }
        );
        let q8 = json!({ "quantization": { "group_size": 32, "bits": 8, "mode": "affine" } });
        assert_eq!(
            WhisperQuantization::from_config(&q8).unwrap(),
            WhisperQuantization {
                group_size: 32,
                bits: 8
            }
        );
        // A partial block keeps the default for the missing field.
        let bits_only = json!({ "quantization": { "bits": 8 } });
        assert_eq!(
            WhisperQuantization::from_config(&bits_only).unwrap(),
            WhisperQuantization {
                group_size: 64,
                bits: 8
            }
        );
        // The extremes MLX can still pack are accepted.
        let edge = json!({ "quantization": { "group_size": 1, "bits": 32 } });
        assert!(WhisperQuantization::from_config(&edge).is_ok());

        // Only a declared block marks a quantized export (and so skips the
        // bf16 -> f16 conversion): absent, `null` and a Hugging Face
        // `quantization_config` keep the dense policy.
        assert!(WhisperQuantization::declared_block(&dense).is_none());
        assert!(WhisperQuantization::declared_block(&json!({ "quantization": null })).is_none());
        let hf = json!({ "quantization_config": { "quant_method": "bitsandbytes" } });
        assert!(WhisperQuantization::declared_block(&hf).is_none());
        assert_eq!(
            WhisperQuantization::declared_block(&q4),
            q4.get("quantization")
        );
        assert!(WhisperQuantization::declared_block(&json!({ "quantization": {} })).is_some());
    }

    #[test]
    fn quantization_refuses_values_that_would_mis_stride_the_model() {
        for (block, want) in [
            (json!({ "group_size": 0, "bits": 4 }), "group_size"),
            (json!({ "group_size": 64, "bits": 0 }), "bits"),
            (json!({ "group_size": 64, "bits": 33 }), "bits"),
            (json!({ "group_size": "64", "bits": 4 }), "malformed"),
            (json!({ "group_size": 64, "bits": 4.5 }), "malformed"),
            (
                json!({ "group_size": 4294967360i64, "bits": 4 }),
                "malformed",
            ),
            (
                json!({ "group_size": 32, "bits": 4, "mode": "mxfp4" }),
                "not supported",
            ),
            (
                json!({ "group_size": 64, "bits": 4, "mode": "Affine" }),
                "mode",
            ),
            (json!(4), "malformed"),
        ] {
            let err = WhisperQuantization::from_config(&json!({ "quantization": block }))
                .unwrap_err()
                .to_string();
            assert!(err.contains(want), "{block}: {err}");
        }
    }

    fn tensor(values: &[f32], shape: &[i32], dtype: i32) -> UniquePtr<mlxcel_core::MlxArray> {
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(values, shape), dtype)
    }

    #[test]
    fn checkpoint_dtype_reads_the_scales_of_a_packed_embedding() {
        use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32, UINT32};
        let mut weights = WeightMap::new();
        assert_eq!(checkpoint_dtype(&weights), FLOAT16);

        weights.insert(
            "decoder.token_embedding.weight".into(),
            tensor(&[1.0; 4], &[2, 2], FLOAT32),
        );
        assert_eq!(checkpoint_dtype(&weights), FLOAT32);

        // Packed table: the uint32 words are not a compute dtype.
        weights.insert(
            "decoder.token_embedding.weight".into(),
            tensor(&[1.0; 4], &[2, 2], UINT32),
        );
        assert_eq!(checkpoint_dtype(&weights), FLOAT16);
        weights.insert(
            "decoder.token_embedding.scales".into(),
            tensor(&[1.0; 2], &[2, 1], BFLOAT16),
        );
        assert_eq!(checkpoint_dtype(&weights), BFLOAT16);
    }

    /// Deterministic values in `[-scale, scale)` from a 64-bit LCG.
    fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// An evaluated MLX array as a safetensors view.
    struct RawTensor {
        dtype: safetensors::Dtype,
        shape: Vec<usize>,
        data: Vec<u8>,
    }

    impl RawTensor {
        fn of(arr: &mlxcel_core::MlxArray) -> Self {
            mlxcel_core::eval(arr);
            let dtype = match mlxcel_core::array_dtype(arr) {
                mlxcel_core::dtype::FLOAT16 => safetensors::Dtype::F16,
                mlxcel_core::dtype::FLOAT32 => safetensors::Dtype::F32,
                mlxcel_core::dtype::UINT32 => safetensors::Dtype::U32,
                other => panic!("unexpected dtype {other}"),
            };
            Self {
                dtype,
                shape: mlxcel_core::array_shape(arr)
                    .iter()
                    .map(|&d| d as usize)
                    .collect(),
                data: mlxcel_core::array_to_raw_bytes(arr),
            }
        }
    }

    impl safetensors::View for &RawTensor {
        fn dtype(&self) -> safetensors::Dtype {
            self.dtype
        }
        fn shape(&self) -> &[usize] {
            &self.shape
        }
        fn data(&self) -> std::borrow::Cow<'_, [u8]> {
            self.data.as_slice().into()
        }
        fn data_len(&self) -> usize {
            self.data.len()
        }
    }

    const TINY_STATE: i32 = 64;
    const TINY_N_VOCAB: i32 = 51865;

    /// A one-layer Whisper with random f16 weights, written twice: as an MLX
    /// 4-bit export (every projection and the token embedding packed, as
    /// `nn.quantize` packs them) and as the dense twin holding exactly the
    /// dequantized values. Both directories carry a synthetic
    /// `multilingual.tiktoken` and no `tokenizer.json`, like the mlx-community
    /// exports.
    fn write_tiny_pair(quant_dir: &Path, dense_dir: &Path) {
        use mlxcel_core::dtype::FLOAT16;
        let s = TINY_STATE;
        let mut dense: Vec<(String, UniquePtr<mlxcel_core::MlxArray>)> = Vec::new();
        let mut seed = 1u64;
        let mut rand = |shape: &[i32], scale: f32| {
            seed += 1;
            let n = shape.iter().product::<i32>() as usize;
            tensor(&lcg(n, seed, scale), shape, FLOAT16)
        };
        let mut linears: Vec<String> = Vec::new();
        let mut push_block = |dense: &mut Vec<(String, UniquePtr<mlxcel_core::MlxArray>)>,
                              prefix: &str,
                              cross: bool| {
            let mut attns = vec!["attn"];
            if cross {
                attns.push("cross_attn");
            }
            for attn in attns {
                for proj in ["query", "key", "value", "out"] {
                    let name = format!("{prefix}.{attn}.{proj}");
                    dense.push((format!("{name}.weight"), rand(&[s, s], 0.2)));
                    if proj != "key" {
                        dense.push((format!("{name}.bias"), rand(&[s], 0.05)));
                    }
                    linears.push(name);
                }
                dense.push((format!("{prefix}.{attn}_ln.weight"), rand(&[s], 1.0)));
                dense.push((format!("{prefix}.{attn}_ln.bias"), rand(&[s], 0.1)));
            }
            for (name, shape) in [("mlp1", [4 * s, s]), ("mlp2", [s, 4 * s])] {
                dense.push((format!("{prefix}.{name}.weight"), rand(&shape, 0.2)));
                dense.push((format!("{prefix}.{name}.bias"), rand(&[shape[0]], 0.05)));
                linears.push(format!("{prefix}.{name}"));
            }
            dense.push((format!("{prefix}.mlp_ln.weight"), rand(&[s], 1.0)));
            dense.push((format!("{prefix}.mlp_ln.bias"), rand(&[s], 0.1)));
        };
        push_block(&mut dense, "encoder.blocks.0", false);
        push_block(&mut dense, "decoder.blocks.0", true);
        dense.push(("encoder.conv1.weight".into(), rand(&[s, 3, 80], 0.1)));
        dense.push(("encoder.conv1.bias".into(), rand(&[s], 0.05)));
        dense.push(("encoder.conv2.weight".into(), rand(&[s, 3, s], 0.1)));
        dense.push(("encoder.conv2.bias".into(), rand(&[s], 0.05)));
        dense.push(("encoder.ln_post.weight".into(), rand(&[s], 1.0)));
        dense.push(("encoder.ln_post.bias".into(), rand(&[s], 0.1)));
        dense.push((
            "decoder.token_embedding.weight".into(),
            rand(&[TINY_N_VOCAB, s], 0.5),
        ));
        dense.push(("decoder.positional_embedding".into(), rand(&[16, s], 0.1)));
        dense.push(("decoder.ln.weight".into(), rand(&[s], 1.0)));
        dense.push(("decoder.ln.bias".into(), rand(&[s], 0.1)));
        linears.push("decoder.token_embedding".into());

        let (group_size, bits) = (64, 4);
        let mut quant: Vec<(String, UniquePtr<mlxcel_core::MlxArray>)> = Vec::new();
        let mut twin: Vec<(String, UniquePtr<mlxcel_core::MlxArray>)> = Vec::new();
        for (key, value) in dense {
            let Some(prefix) = key
                .strip_suffix(".weight")
                .filter(|p| linears.iter().any(|l| l == p))
            else {
                twin.push((key.clone(), mlxcel_core::copy(&value)));
                quant.push((key, value));
                continue;
            };
            let q = mlxcel_core::quantize_weights(&value, group_size, bits);
            let (w, scales, biases) = (
                mlxcel_core::quantized_weights_w(&q),
                mlxcel_core::quantized_weights_scales(&q),
                mlxcel_core::quantized_weights_biases(&q),
            );
            // SAFETY: `biases` outlives the call.
            let deq = unsafe {
                mlxcel_core::dequantize(
                    &w,
                    &scales,
                    biases.as_ref().unwrap() as *const _,
                    group_size,
                    bits,
                    "affine",
                )
            };
            twin.push((key.clone(), mlxcel_core::astype(&deq, FLOAT16)));
            quant.push((format!("{prefix}.scales"), scales));
            quant.push((format!("{prefix}.biases"), biases));
            quant.push((key, w));
        }

        let dims = json!({
            "n_mels": 80, "n_audio_ctx": 8, "n_audio_state": s, "n_audio_head": 2,
            "n_audio_layer": 1, "n_vocab": TINY_N_VOCAB, "n_text_ctx": 16, "n_text_state": s,
            "n_text_head": 2, "n_text_layer": 1, "model_type": "whisper"
        });
        for (dir, tensors, quantized) in [(quant_dir, &quant, true), (dense_dir, &twin, false)] {
            let mut config = dims.clone();
            if quantized {
                config["quantization"] = json!({ "group_size": group_size, "bits": bits });
            }
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            let raw: Vec<(String, RawTensor)> = tensors
                .iter()
                .map(|(k, v)| (k.clone(), RawTensor::of(v)))
                .collect();
            let views: Vec<(&str, &RawTensor)> = raw.iter().map(|(k, v)| (k.as_str(), v)).collect();
            safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
            tokenizer::tests::write_rank_file(dir, "multilingual.tiktoken", 50257);
        }
    }

    /// Logits `[seq, n_vocab]` (f32) of the decoder over `tokens` for one mel.
    fn tiny_logits(model: &WhisperModel, mel: &mlxcel_core::MlxArray, tokens: &[i32]) -> Vec<f32> {
        let features = model.encoder.forward(mel);
        let toks = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let n = model.decoder.num_layers();
        let mut self_caches: Vec<Option<layers::KvCache>> = (0..n).map(|_| None).collect();
        let mut cross_caches: Vec<Option<layers::KvCache>> = (0..n).map(|_| None).collect();
        let logits =
            model
                .decoder
                .forward(&toks, &features, 0, &mut self_caches, &mut cross_caches);
        let logits = mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&logits);
        mlxcel_core::array_to_raw_bytes(&logits)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    #[test]
    fn quantized_mlx_export_loads_and_matches_its_dequantized_twin() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let quant_dir = tempfile::tempdir().unwrap();
        let dense_dir = tempfile::tempdir().unwrap();
        write_tiny_pair(quant_dir.path(), dense_dir.path());

        // No tokenizer.json in either directory: the rank file is the tokenizer.
        let quant = WhisperModel::load(quant_dir.path()).expect("load the 4-bit export");
        let dense = WhisperModel::load(dense_dir.path()).expect("load the dense twin");
        assert_eq!(quant.dtype, mlxcel_core::dtype::FLOAT16);
        assert_eq!(dense.dtype, mlxcel_core::dtype::FLOAT16);
        assert_eq!(quant.tokenizer.sot, 50258);
        assert!(quant.tokenizer.multilingual);

        let mel = tensor(
            &lcg(16 * 80, 99, 1.0),
            &[1, 16, 80],
            mlxcel_core::dtype::FLOAT16,
        );
        let tokens = quant.tokenizer.initial_tokens(Some("en"), false);
        assert_eq!(tokens, vec![50258, 50259, 50359, 50363]);
        let q = tiny_logits(&quant, &mel, &tokens);
        let d = tiny_logits(&dense, &mel, &tokens);
        assert_eq!(q.len(), tokens.len() * TINY_N_VOCAB as usize);
        assert!(q.iter().all(|v| v.is_finite()));

        // The packed matmuls and the dense ones over the same dequantized
        // values differ only in f16 accumulation order.
        let scale = d.iter().fold(0f32, |m, v| m.max(v.abs()));
        let max_diff = q
            .iter()
            .zip(&d)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(scale > 1.0, "degenerate logits: max |logit| {scale}");
        assert!(
            max_diff <= 0.02 * scale,
            "4-bit logits drift from the dequantized twin: max diff {max_diff} vs max |logit| {scale}"
        );
        for (pos, (qr, dr)) in q
            .chunks_exact(TINY_N_VOCAB as usize)
            .zip(d.chunks_exact(TINY_N_VOCAB as usize))
            .enumerate()
        {
            let argmax = |row: &[f32]| {
                row.iter()
                    .enumerate()
                    .fold(
                        (0, f32::NEG_INFINITY),
                        |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                    )
                    .0
            };
            assert_eq!(
                argmax(qr),
                argmax(dr),
                "position {pos}: greedy pick differs"
            );
        }
    }
}
