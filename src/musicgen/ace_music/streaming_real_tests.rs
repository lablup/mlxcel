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

//! The streaming mode on the released checkpoint.
//!
//! Ignored: they read the checkpoint root from `MLXCEL_ACE_MUSIC_DIR`.

use std::path::{Path, PathBuf};

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::ace_music::dit::TextEncoderPrecision;
use crate::musicgen::{
    FAMILIES, MusicGenerationModel, MusicLoadOptions, resolve_family, run_request, stream_request,
};

fn directory(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).expect(name))
}

fn load(root: &Path, draft: &str) -> Box<dyn MusicGenerationModel> {
    let options = MusicLoadOptions {
        draft: Some(draft.to_string()),
        ..MusicLoadOptions::default()
    };
    let family = resolve_family(root, &options, FAMILIES).expect("a family");
    (family.load)(root, &options).expect("load")
}

fn jazz(seconds: f64) -> MusicRequest {
    MusicRequest {
        duration: Some(seconds),
        ..MusicRequest::new(
            "a warm instrumental jazz trio with piano, upright bass and brushed drums",
            42,
        )
    }
}

/// Largest and root mean square difference, and the latter relative to
/// `reference`.
fn difference(found: &[f32], reference: &[f32]) -> (f64, f64, f64) {
    assert_eq!(found.len(), reference.len());
    let (mut largest, mut error, mut signal) = (0f64, 0f64, 0f64);
    for (&found, &reference) in found.iter().zip(reference) {
        let difference = f64::from(found) - f64::from(reference);
        largest = largest.max(difference.abs());
        error += difference * difference;
        signal += f64::from(reference) * f64::from(reference);
    }
    let rms = (error / found.len() as f64).sqrt();
    (largest, rms, (error / signal).sqrt())
}

/// The product's renderer, keeping what every window gave.
struct Recorder<'a> {
    inner: ModelRenderer<'a>,
    latents: Vec<Vec<f32>>,
    audio: Vec<Vec<f32>>,
}

impl WindowRenderer for Recorder<'_> {
    type Latents = UniquePtr<MlxArray>;

    fn format(&self) -> (usize, u32, u16) {
        self.inner.format()
    }

    fn denoise(
        &mut self,
        input: &WindowInput<'_, Self::Latents>,
        step: Step<'_>,
    ) -> anyhow::Result<Self::Latents> {
        let latents = self.inner.denoise(input, step)?;
        let values = mlxcel_core::utils::try_array_to_vec_f32(&latents).expect("latents");
        self.latents.push(values);
        Ok(latents)
    }

    fn decode(
        &mut self,
        latents: &Self::Latents,
        step: Step<'_>,
        emit: &mut dyn FnMut(PcmPiece) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let mut audio = Vec::new();
        self.inner.decode(latents, step, &mut |piece| {
            audio.extend_from_slice(&piece.samples);
            emit(piece)
        })?;
        self.audio.push(audio);
        Ok(())
    }
}

/// Compare with a song of `python -m acemusic.generate`, which streams fixed
/// windows. `MLXCEL_ACE_MUSIC_STREAM_REF` holds `condition.json`
/// (`state.condition`, with the language from `dit_language`, and `seed` of the
/// saved session) and `ref.safetensors`
/// with, from the reference's DiT, decoder and `Timeline` over that song:
/// `tokens`, the encoded `caption` and `lyrics`, `latents.N` and `audio.N` of
/// window N, and `pcm`; `pcm32` is `pcm` with the DiT in float32. For the
/// crossfade alone it has random `windows` of a song of 1,301 frames and what
/// `Timeline.accept` makes of them, `blended`.
#[test]
#[ignore = "needs the ACE-Music checkpoint and a reference run"]
fn the_audio_matches_the_reference_for_the_same_tokens() {
    let _guard = mlx_test_guard();
    let reference = directory("MLXCEL_ACE_MUSIC_STREAM_REF");
    let tensors =
        mlxcel_core::weights::load_safetensors(reference.join("ref.safetensors")).expect("tensors");
    let values = |name: &str| {
        let tensor = tensors.get(name).expect(name);
        mlxcel_core::utils::try_array_to_vec_f32(tensor).expect(name)
    };

    let (windows, blended) = (values("windows"), values("blended"));
    let mut flow = CrossfadeTimeline::new(CrossfadeConfig {
        window_frames: 768,
        hop_frames: 512,
        samples_per_frame: 1920,
        channels: 2,
    })
    .expect("a timeline");
    let (mut at, mut found) = (0, Vec::new());
    while let Some(window) = flow.next_window(1301, true).expect("complete") {
        let end = at + window.frames.len() * 1920 * 2;
        let start = window.frames.start * 1920;
        found.extend(flow.accept(start, windows[at..end].to_vec()).expect("fits"));
        at = end;
    }
    assert_eq!(at, windows.len());
    let mut pairs = found.iter().zip(&blended);
    let equal = pairs.all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(equal && found.len() == blended.len(), "the crossfade alone");

    let text = std::fs::read_to_string(reference.join("condition.json")).expect("a condition");
    let given: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    let field = |name: &str| match &given[name] {
        serde_json::Value::Null => None,
        serde_json::Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    };
    let condition = Condition {
        caption: field("caption").expect("a caption"),
        lyrics: field("lyrics").unwrap_or_default(),
        duration_seconds: given["duration_seconds"].as_f64().expect("seconds"),
        bpm: field("bpm"),
        time_signature: field("timesignature"),
        key_scale: field("keyscale"),
        vocal_language: field("vocal_language").expect("a language"),
    };
    let codes: Vec<u32> = values("tokens").iter().map(|code| *code as u32).collect();
    let root = directory("MLXCEL_ACE_MUSIC_DIR");
    let dit = AceMusicDit::load(&root.join("dit"), TextEncoderPrecision::Bits8).expect("the DiT");
    let decoder = AceMusicDecoder::load(&root.join("decoder")).expect("the decoder");
    let request = MusicRequest::new("", given["seed"].as_u64().expect("a seed"));
    let count = (0..)
        .take_while(|n| tensors.contains_key(&format!("latents.{n}")))
        .count();
    let report = |name: &str, (largest, rms, relative): (f64, f64, f64)| {
        println!("{name}: largest {largest:.3e}, rms {rms:.3e}, relative {relative:.3e}");
        relative
    };

    for index in 0..count {
        let mut renderer = ModelRenderer::new(&dit, &decoder, &request);
        let (mut audio, latents) = (Vec::new(), &tensors[&format!("latents.{index}")]);
        renderer
            .decode(latents, &mut || Ok(()), &mut |piece| {
                audio.extend_from_slice(&piece.samples);
                Ok(())
            })
            .expect("audio");
        let name = format!("decoder alone, window {index}");
        report(
            &name,
            difference(&audio, &values(&format!("audio.{index}"))),
        );
    }

    for own_text in [false, true] {
        let mut renderer = Recorder {
            inner: ModelRenderer::new(&dit, &decoder, &request),
            latents: Vec::new(),
            audio: Vec::new(),
        };
        let own = dit.encode_condition(&condition).expect("a condition");
        let given = |name: &str| mlxcel_core::copy(tensors.get(name).expect(name));
        let text = match own_text {
            true => own,
            false => {
                for (name, own) in [("caption", &own.caption), ("lyrics", &own.lyrics)] {
                    let own = mlxcel_core::utils::try_array_to_vec_f32(own).expect(name);
                    report(name, difference(&own, &values(name)));
                }
                EncodedCondition {
                    caption: given("caption"),
                    lyrics: given("lyrics"),
                }
            }
        };
        renderer.inner.encoded = Some(text);
        let mut pcm = Vec::new();
        let mut sink = |piece: MusicPiece<'_>| {
            pcm.extend_from_slice(piece.samples);
            Ok(())
        };
        let mut stream = SongStream::new(&mut renderer, &mut sink).expect("a stream");
        stream
            .finish(&codes, &condition, &mut |_| Ok(()))
            .expect("the end");
        assert_eq!(renderer.latents.len(), count);
        println!("own text: {own_text}");
        for index in 0..count {
            let latents = values(&format!("latents.{index}"));
            report(
                &format!("latents {index}"),
                difference(&renderer.latents[index], &latents),
            );
            let audio = values(&format!("audio.{index}"));
            report(
                &format!("audio {index}"),
                difference(&renderer.audio[index], &audio),
            );
        }
        report(
            "song, reference DiT in float32",
            difference(&pcm, &values("pcm32")),
        );
        let relative = report("song", difference(&pcm, &values("pcm")));
        assert!(relative < 0.1, "{relative}");
    }
}

/// With drafting too: rendering between two rounds changes neither the language
/// model's state nor the drafter's.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_DIR"]
fn a_streamed_song_has_the_tokens_of_the_whole_one() {
    let _guard = mlx_test_guard();
    // With the most tokens a step can add to the music.
    for (draft, step) in [("off", 1), ("on", 4)] {
        let mut model = load(&directory("MLXCEL_ACE_MUSIC_DIR"), draft);
        let request = jazz(50.0);
        let whole = run_request(model.as_mut(), &request, &mut |_| Ok(())).expect("a song");
        for _ in 0..2 {
            let (tokens, samples) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
            let first = std::cell::Cell::new(None);
            let song = stream_request(
                model.as_mut(),
                &request,
                &mut |point| {
                    if point.stage == "music" {
                        tokens.set(point.index);
                    }
                    Ok(())
                },
                &mut |piece| {
                    first.set(first.get().or(Some(tokens.get())));
                    samples.set(samples.get() + piece.samples.len());
                    Ok(())
                },
            )
            .expect("a song");
            assert_eq!(song.tokens, whole.output.tokens);
            assert_eq!(
                (&song.plan, &song.score),
                (&whole.output.plan, &whole.output.score)
            );
            assert_eq!(samples.get(), song.tokens.len() * 1920 * 2);
            let first = first.get().expect("audio");
            assert!(
                (WINDOW_FRAMES..WINDOW_FRAMES + step).contains(&first),
                "the first audio at {first}"
            );
            assert!(song.tokens.len() > WINDOW_FRAMES);
            let drafted = song.stages.iter().any(|stage| stage.drafts.is_some());
            assert_eq!(drafted, draft == "on");
            println!("{draft}, {} tokens: {:?}", song.tokens.len(), song.stages);
        }
    }
}

#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_DIR"]
fn the_estimate_covers_the_peak_of_streamed_songs() {
    use mlxcel_core::memory::{peak_memory, reset_peak_memory};
    let _guard = mlx_test_guard();
    let root = directory("MLXCEL_ACE_MUSIC_DIR");
    let mut model = load(&root, "on");
    for seconds in [180.0, 600.0] {
        let options = MusicLoadOptions {
            draft: Some("on".to_string()),
            ..MusicLoadOptions::default()
        };
        let estimate =
            super::super::memory::estimate(&root, &options, Some(seconds)).expect("an estimate");
        let mut peaks = std::collections::BTreeMap::new();
        let mut stage = "load";
        reset_peak_memory();
        // One solver interval costs the memory of many.
        let request = MusicRequest {
            steps: Some(1),
            ..jazz(seconds)
        };
        let mut note = |next| {
            let peak = peaks.entry(stage).or_insert(0);
            *peak = peak_memory().max(*peak);
            if next != stage {
                stage = next;
                reset_peak_memory();
            }
        };
        let song = stream_request(
            model.as_mut(),
            &request,
            &mut |point| {
                note(point.stage);
                Ok(())
            },
            &mut |_| Ok(()),
        )
        .expect("a song");
        note("end");
        let peak = *peaks.values().max().expect("a stage");
        println!(
            "{seconds} s, {} tokens: peak {peak}, estimate {}, {peaks:?}",
            song.tokens.len(),
            estimate.total_bytes
        );
        assert!(estimate.total_bytes >= peak, "{peak}");
    }
}
