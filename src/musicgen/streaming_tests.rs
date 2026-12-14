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

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::pipeline::{MusicCancelled, MusicOutput};
use crate::musicgen::testing::StubModel;

/// Gives `pieces` to the sink as they are.
struct Pieces(Vec<(Vec<f32>, u32, u16)>);

impl MusicGenerationModel for Pieces {
    fn generate(
        &mut self,
        _request: &MusicRequest,
        _control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError> {
        unreachable!("only streamed")
    }

    fn stream(
        &mut self,
        _request: &MusicRequest,
        _control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError> {
        for (samples, sample_rate, channels) in &self.0 {
            sink(MusicPiece {
                samples,
                sample_rate: *sample_rate,
                channels: *channels,
            })?;
        }
        Ok(StreamedMusic {
            plan: String::new(),
            score: None,
            tokens: vec![1],
            stages: Vec::new(),
            warnings: Vec::new(),
        })
    }
}

/// The samples the sink got, and how the request ended.
fn stream(
    model: &mut dyn MusicGenerationModel,
    prompt: &str,
) -> (Vec<f32>, Result<StreamedMusic, MusicError>) {
    let mut samples = Vec::new();
    let request = MusicRequest::new(prompt, 7);
    let result = stream_request(model, &request, &mut |_| Ok(()), &mut |piece| {
        samples.extend_from_slice(piece.samples);
        Ok(())
    });
    (samples, result)
}

#[test]
fn the_audio_goes_to_the_sink_at_the_models_level() {
    let _guard = mlx_test_guard();
    let (samples, song) = stream(&mut StubModel::default(), "a song");
    // Beyond full scale, and left so.
    assert_eq!(samples, [0.0, -2.0, 1.0, 0.5]);
    let song = song.expect("a song");
    assert_eq!(song.tokens, [7, 7]);
    assert_eq!(song.plan, "plan for a song");
}

#[test]
fn malformed_audio_never_reaches_the_sink() {
    let _guard = mlx_test_guard();
    let good = (vec![0.5, 0.25], 48_000, 2);
    for (bad, message) in [
        ((vec![], 48_000, 2), "malformed"),
        ((vec![0.0; 3], 48_000, 2), "malformed"),
        ((vec![0.0; 2], 48_000, 0), "malformed"),
        ((vec![0.0; 2], 0, 2), "malformed"),
        ((vec![0.0; 2], 24_000, 2), "malformed"),
        ((vec![0.0; 2], 48_000, 1), "malformed"),
        ((vec![0.0, f32::NAN], 48_000, 2), "not finite at sample 3"),
        ((vec![f32::INFINITY, 0.0], 48_000, 2), "at sample 2"),
    ] {
        let shown = format!("{bad:?}");
        let (samples, result) = stream(&mut Pieces(vec![good.clone(), bad, good.clone()]), "");
        assert_eq!(samples, good.0, "{shown}");
        let error = result.expect_err("bad audio").to_string();
        assert!(error.contains(message), "{shown}: {error}");
    }
    let (_, result) = stream(&mut Pieces(Vec::new()), "");
    assert!(
        result
            .expect_err("silence")
            .to_string()
            .contains("no audio")
    );
}

#[test]
fn errors_of_the_model_the_control_and_the_sink_end_the_song() {
    let _guard = mlx_test_guard();
    let (samples, result) = stream(&mut StubModel::default(), "breaks");
    assert_eq!(samples, [0.0, -2.0]);
    assert!(matches!(result, Err(MusicError::Failed(_))), "{result:?}");

    let request = MusicRequest::new("a song", 7);
    let mut model = StubModel::default();
    let mut unused = |_: MusicPiece<'_>| panic!("no audio yet");
    let stop = &mut |_| Err(MusicCancelled);
    let result = stream_request(&mut model, &request, stop, &mut unused);
    assert_eq!(result, Err(MusicCancelled.into()));

    let mut calls = 0;
    let result = stream_request(&mut model, &request, &mut |_| Ok(()), &mut |_| {
        calls += 1;
        Err(MusicCancelled.into())
    });
    assert_eq!((result, calls), (Err(MusicCancelled.into()), 1));
}
