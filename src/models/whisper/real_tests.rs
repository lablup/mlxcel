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

//! Real-checkpoint parity against mlx-whisper, ignored by default.
//!
//! `scripts/whisper_mlx_reference.py` writes the reference for one checkpoint
//! and one clip. Point the tests at both:
//!
//! ```text
//! MLXCEL_TEST_WHISPER_DIR=<checkpoint dir> \
//! MLXCEL_TEST_WHISPER_REFERENCE=<ref.safetensors> \
//! MLXCEL_TEST_WHISPER_TOKENIZER_REFERENCE=<tok.json> \
//! cargo test --lib models::whisper::real_tests -- --ignored --nocapture
//! ```
//!
//! `MLXCEL_TEST_WHISPER_HF_TOKENIZER` may name an openai/whisper
//! `tokenizer.json` to compare the vocabulary built from the rank file against,
//! id by id.

use std::collections::HashMap;
use std::path::PathBuf;

use super::WhisperModel;
use super::decoding::transcribe_segment;
use super::layers::KvCache;
use super::tokenizer::{is_multilingual_vocab, tokenizer_from_tiktoken};

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The tensors and metadata `scripts/whisper_mlx_reference.py` writes.
struct Reference {
    audio: Vec<f32>,
    mel: Vec<f32>,
    mel_shape: Vec<i32>,
    tokens: Vec<i32>,
    prompt_len: usize,
    logits: Vec<f32>,
    text: String,
    language: String,
}

fn read_reference(path: &PathBuf) -> Reference {
    let bytes = std::fs::read(path).expect("read the reference");
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).expect("reference header");
    let meta = header.metadata().clone().unwrap_or_default();
    let file = safetensors::SafeTensors::deserialize(&bytes).expect("reference tensors");
    let f32s = |name: &str| -> (Vec<f32>, Vec<i32>) {
        let t = file
            .tensor(name)
            .unwrap_or_else(|_| panic!("reference has no {name}"));
        assert_eq!(t.dtype(), safetensors::Dtype::F32, "{name}");
        let values = t
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (values, t.shape().iter().map(|&d| d as i32).collect())
    };
    let i32s = |name: &str| -> Vec<i32> {
        let t = file
            .tensor(name)
            .unwrap_or_else(|_| panic!("reference has no {name}"));
        assert_eq!(t.dtype(), safetensors::Dtype::I32, "{name}");
        t.data()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let (audio, _) = f32s("audio");
    let (mel, mel_shape) = f32s("mel");
    let (logits, _) = f32s("logits");
    Reference {
        audio,
        mel,
        mel_shape,
        tokens: i32s("tokens"),
        prompt_len: i32s("prompt_len")[0] as usize,
        logits,
        text: meta.get("text").cloned().unwrap_or_default(),
        language: meta.get("language").cloned().unwrap_or_default(),
    }
}

fn host_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
    let arr = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&arr);
    mlxcel_core::array_to_raw_bytes(&arr)
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Index and value of the largest entry, and the gap to the runner-up.
fn top2(row: &[f32]) -> (usize, f32) {
    let (mut best, mut first, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > first {
            (best, second, first) = (i, first, v);
        } else if v > second {
            second = v;
        }
    }
    (best, first - second)
}

/// Greedy tokens, detected language and decoded text equal mlx-whisper's on
/// the same mel window, the teacher-forced logits agree on every decided
/// position, and transcribing the clip through mlxcel's own front end gives
/// the same text.
#[test]
#[ignore = "needs MLXCEL_TEST_WHISPER_DIR and MLXCEL_TEST_WHISPER_REFERENCE"]
fn greedy_decode_and_logits_match_mlx_whisper() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (Some(dir), Some(reference)) = (
        env_path("MLXCEL_TEST_WHISPER_DIR"),
        env_path("MLXCEL_TEST_WHISPER_REFERENCE"),
    ) else {
        eprintln!("skipping: MLXCEL_TEST_WHISPER_DIR / MLXCEL_TEST_WHISPER_REFERENCE unset");
        return;
    };
    let model = WhisperModel::load(&dir).expect("load the checkpoint");
    let r = read_reference(&reference);
    let n_vocab = model.dims.n_vocab;

    let mel = mlxcel_core::from_slice_f32(&r.mel, &r.mel_shape);
    let mel = mlxcel_core::astype(&mel, model.dtype);
    let features = model.encoder.forward(&mel);

    let (generated, language) = transcribe_segment(
        &model.decoder,
        &features,
        &model.tokenizer,
        n_vocab,
        model.dims.n_text_ctx,
        None,
        false,
    )
    .expect("greedy decode");
    let want = &r.tokens[r.prompt_len..];
    eprintln!(
        "greedy: {} tokens (reference {}), language {language:?} (reference {:?})",
        generated.len(),
        want.len(),
        r.language
    );
    assert_eq!(generated, want, "greedy tokens differ from mlx-whisper");
    if is_multilingual_vocab(n_vocab) {
        assert_eq!(language.as_deref(), Some(r.language.as_str()));
    } else {
        assert_eq!(language, None, "an English-only model detects no language");
    }
    let prompt = model.tokenizer.initial_tokens(language.as_deref(), false);
    assert_eq!(prompt, &r.tokens[..r.prompt_len], "decoder prompt differs");
    let text = model.tokenizer.decode_text(&generated);
    eprintln!("text: {text:?}");
    assert_eq!(text, r.text, "decoded text differs from mlx-whisper");

    // Teacher-forced logits over the reference prompt + tokens.
    let n = model.decoder.num_layers();
    let mut self_caches: Vec<Option<KvCache>> = (0..n).map(|_| None).collect();
    let mut cross_caches: Vec<Option<KvCache>> = (0..n).map(|_| None).collect();
    let tokens = mlxcel_core::from_slice_i32(&r.tokens, &[1, r.tokens.len() as i32]);
    let logits = model
        .decoder
        .forward(&tokens, &features, 0, &mut self_caches, &mut cross_caches);
    let ours = host_f32(&logits);
    assert_eq!(ours.len(), r.logits.len(), "logit shape differs");
    let width = n_vocab as usize;
    let (mut max_diff, mut sum_diff, mut decided, mut agree) = (0f32, 0f64, 0, 0);
    for (pos, (a, b)) in ours
        .chunks_exact(width)
        .zip(r.logits.chunks_exact(width))
        .enumerate()
    {
        let diff = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        sum_diff += f64::from(diff);
        max_diff = max_diff.max(diff);
        let ((ia, _), (ib, gap)) = (top2(a), top2(b));
        if pos + 1 >= r.prompt_len && gap > 0.5 {
            decided += 1;
            agree += usize::from(ia == ib);
            assert_eq!(
                ia, ib,
                "position {pos}: argmax differs (reference gap {gap})"
            );
        }
    }
    let positions = r.tokens.len();
    eprintln!(
        "logits over {positions} positions: max |diff| {max_diff:.4}, mean per-position max \
         {:.4}; argmax agrees on {agree}/{decided} decided positions",
        sum_diff / positions as f64
    );

    // The whole clip through mlxcel's own log-mel front end.
    let transcript = model
        .transcribe(&r.audio, None, false)
        .expect("transcribe the clip");
    eprintln!("transcribe: {:?}", transcript.text);
    assert_eq!(
        transcript.text.trim(),
        r.text.trim(),
        "end-to-end text differs"
    );
}

/// The tokenizer built from the checkpoint's rank file numbers every special
/// token and encodes a multilingual corpus exactly as tiktoken does, and, when
/// an openai/whisper `tokenizer.json` is given, spells every id the same.
#[test]
#[ignore = "needs MLXCEL_TEST_WHISPER_DIR and MLXCEL_TEST_WHISPER_TOKENIZER_REFERENCE"]
fn tiktoken_vocab_matches_tiktoken() {
    let (Some(dir), Some(reference)) = (
        env_path("MLXCEL_TEST_WHISPER_DIR"),
        env_path("MLXCEL_TEST_WHISPER_TOKENIZER_REFERENCE"),
    ) else {
        eprintln!(
            "skipping: MLXCEL_TEST_WHISPER_DIR / MLXCEL_TEST_WHISPER_TOKENIZER_REFERENCE unset"
        );
        return;
    };
    let r: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&reference).expect("read")).expect("json");
    let n_vocab = r["n_vocab"].as_i64().expect("n_vocab") as i32;
    let name = if is_multilingual_vocab(n_vocab) {
        "multilingual.tiktoken"
    } else {
        "gpt2.tiktoken"
    };
    let started = std::time::Instant::now();
    let tok = tokenizer_from_tiktoken(&dir.join(name), n_vocab).expect("build the tokenizer");
    eprintln!("built from {name} in {:?}", started.elapsed());
    assert_eq!(
        tok.get_vocab_size(true) as i64,
        r["n_vocab_encoding"].as_i64().unwrap()
    );

    let special: HashMap<String, u32> =
        serde_json::from_value(r["special"].clone()).expect("special map");
    for (token, &id) in &special {
        assert_eq!(tok.token_to_id(token), Some(id), "{token}");
    }
    let texts = r["texts"].as_array().unwrap();
    let ids = r["ids"].as_array().unwrap();
    for (text, want) in texts.iter().zip(ids) {
        let text = text.as_str().unwrap();
        let want: Vec<u32> = serde_json::from_value(want.clone()).unwrap();
        let got = tok.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(got, want, "encode {text:?}");
        assert_eq!(tok.decode(&got, false).unwrap(), text, "decode {text:?}");
    }
    eprintln!(
        "{} specials and {} corpus strings match tiktoken",
        special.len(),
        texts.len()
    );

    if let Some(hf) = env_path("MLXCEL_TEST_WHISPER_HF_TOKENIZER") {
        let hf = tokenizers::Tokenizer::from_file(&hf).expect("load the HF tokenizer.json");
        let mut differing = Vec::new();
        for id in 0..n_vocab as u32 {
            let (a, b) = (tok.id_to_token(id), hf.id_to_token(id));
            if a != b {
                differing.push((id, a, b));
            }
        }
        eprintln!("ids spelled differently from tokenizer.json: {differing:?}");
        // openai/whisper renamed `<|nocaptions|>` to `<|nospeech|>`, and the
        // English-only Hugging Face files still spell Hebrew with the old
        // `iw` code; both predate the rank-file numbering they share. Nothing
        // else may differ.
        let renamed = [("<|nospeech|>", "<|nocaptions|>"), ("<|he|>", "<|iw|>")];
        assert!(
            differing.iter().all(|(_, a, b)| renamed
                .iter()
                .any(|(x, y)| a.as_deref() == Some(*x) && b.as_deref() == Some(*y))),
            "{differing:?}"
        );
    }
}
