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

#[test]
fn a_new_request_leaves_everything_but_the_prompt_to_the_model() {
    let request = MusicRequest::new("a song", 5);
    assert_eq!(request.prompt, "a song");
    assert_eq!(request.seed, 5);
    assert!(request.lyrics.is_empty());
    assert!(request.use_score);
    assert_eq!(
        (request.duration, request.bpm, request.steps),
        (None, None, None)
    );
    assert_eq!(
        (&request.key, &request.time_signature, &request.language),
        (&None, &None, &None)
    );
    assert_eq!(request.score, None);
}

#[test]
fn every_field_is_named_as_the_http_body_spells_it() {
    let names = [
        (MusicField::Prompt, "prompt"),
        (MusicField::Lyrics, "lyrics"),
        (MusicField::Duration, "duration"),
        (MusicField::Bpm, "bpm"),
        (MusicField::Key, "key"),
        (MusicField::TimeSignature, "time_signature"),
        (MusicField::Language, "language"),
        (MusicField::Score, "score"),
        (MusicField::Steps, "steps"),
    ];
    for (field, name) in names {
        assert_eq!(field.name(), name);
        let error = InvalidMusicRequest::new(field, "too much");
        assert_eq!(error.to_string(), format!("invalid `{name}`: too much"));
    }
}

#[test]
fn errors_keep_their_kind_when_they_travel() {
    let invalid = InvalidMusicRequest::new(MusicField::Bpm, "no");
    assert_eq!(
        MusicError::from(invalid.clone()),
        MusicError::Invalid(invalid.clone())
    );
    assert_eq!(MusicError::from(invalid).to_string(), "invalid `bpm`: no");
    assert_eq!(
        MusicError::from(MusicCancelled),
        MusicError::Cancelled(MusicCancelled)
    );
    assert_eq!(
        MusicError::Cancelled(MusicCancelled).to_string(),
        "music generation was cancelled"
    );
    assert_eq!(
        MusicError::Failed("it broke".into()).to_string(),
        "it broke"
    );
}
