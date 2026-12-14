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

//! The stage logic over a model that writes a script: every token is one
//! character, so token counts are text lengths.

use super::driver::write_song;
use super::driver_test_support::{Characters, END, FIRST_MUSIC, Pass, Scripted, TURN_END};
use super::request::{Prepared, SongRequest};
use super::tokens::{MUSIC_CODES, TokenIds};
use super::{FinishReason, Song, SongStage, StageError};
use crate::musicgen::stage_decode::TextCodec;

const PLAN: &str = "<think>\nbpm: 96\ncaption: calm\nduration: 60\nkeyscale: C major\n\
                    language: en\ntimesignature: 4\n</think>";

fn ids() -> TokenIds {
    TokenIds {
        first_music: FIRST_MUSIC,
        end_of_text: END,
        stops: [END, TURN_END],
    }
}

fn request() -> SongRequest {
    SongRequest {
        caption: "calm".to_string(),
        lyrics: "words".to_string(),
        seed: 10,
        ..SongRequest::default()
    }
}

fn run(model: &mut Scripted, request: &SongRequest) -> Result<Song, StageError> {
    let prepared = Prepared::new(request).expect("a valid request");
    write_song(model, &Characters, &ids(), &prepared, &mut |_| Ok(()))
}

fn chat(use_abc: bool) -> String {
    format!(
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given \
         conditions:<|im_end|>\n<|im_start|>user\n# Caption\ncalm\n\n# Lyric\nwords\n\n\n\
         # Reference\nnone\nuse_abc: {use_abc}<|im_end|>\n<|im_start|>assistant\n"
    )
}

#[test]
fn a_song_without_a_score_runs_two_stages() {
    let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Codes(&[5, 0, 32_767])]);
    let song = run(&mut model, &request()).expect("song");
    assert_eq!(song.codes, [5, 0, 32_767]);
    assert_eq!(song.plan, PLAN);
    assert_eq!(song.score, None);
    assert!(song.warnings.is_empty());
    let finishes: Vec<_> = song
        .stages
        .iter()
        .map(|s| (s.stage, s.finish, s.tokens))
        .collect();
    assert_eq!(
        finishes,
        [
            (SongStage::Plan, FinishReason::Stop, PLAN.len()),
            (SongStage::Music, FinishReason::Stop, 3),
        ]
    );
    let condition = &song.condition;
    assert_eq!(condition.caption, "calm");
    assert_eq!(condition.lyrics, "words");
    assert_eq!(condition.duration_seconds, 60.0);
    assert_eq!(condition.bpm.as_deref(), Some("96"));
    assert_eq!(condition.time_signature.as_deref(), Some("4"));
    assert_eq!(condition.key_scale.as_deref(), Some("C major"));
    assert_eq!(condition.vocal_language, "en");
    assert_eq!(model.starts[0].prompt, chat(false));
    assert_eq!(model.starts[0].seed, 10);
    assert_eq!(model.starts[1].prompt, format!("{}{PLAN}\n\n", chat(false)));
    assert_eq!(model.starts[1].seed, 11);
}

#[test]
fn a_generated_score_goes_into_the_music_prompt() {
    let score = "X:1\nK:C\nCDEF|\n</abc>";
    let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Text(score), Pass::Codes(&[1])]);
    let song = run(
        &mut model,
        &SongRequest {
            use_abc: true,
            ..request()
        },
    )
    .expect("song");
    assert_eq!(song.score.as_deref(), Some("X:1\nK:C\nCDEF|\n"));
    assert!(song.warnings.is_empty());
    let prefix = format!("{}{PLAN}\n<abc>\n", chat(true));
    assert_eq!(model.starts[1].prompt, prefix);
    assert_eq!(model.starts[1].seed, 10);
    assert_eq!(model.starts[2].prompt, format!("{prefix}{score}\n\n"));
    assert_eq!(model.starts[2].seed, 11);
}

#[test]
fn an_unclosed_score_keeps_its_complete_bars() {
    let mut model = Scripted::new(&[
        Pass::Text(PLAN),
        Pass::Forever("K:C\nCDEF|GA"),
        Pass::Codes(&[1]),
    ]);
    let song = run(
        &mut model,
        &SongRequest {
            use_abc: true,
            ..request()
        },
    )
    .expect("song");
    assert_eq!(song.stages[1].finish, FinishReason::Length);
    assert_eq!(song.stages[1].tokens, 8192);
    assert_eq!(song.warnings.len(), 1);
    let score = song.score.expect("score");
    assert!(score.starts_with("K:C\nCDEF|") && score.ends_with("|\n"));
    let expected = format!("{}{PLAN}\n<abc>\n{score}</abc>\n\n", chat(true));
    assert_eq!(model.starts[2].prompt, expected);
}

#[test]
fn a_score_without_a_bar_is_left_out_of_a_new_prompt() {
    let mut model = Scripted::new(&[
        Pass::Text(PLAN),
        Pass::Forever("K:C\nCDEF "),
        Pass::Codes(&[1]),
    ]);
    let song = run(
        &mut model,
        &SongRequest {
            use_abc: true,
            ..request()
        },
    )
    .expect("song");
    assert_eq!(song.score, None);
    assert_eq!(song.warnings.len(), 1);
    assert_eq!(model.starts[2].prompt, format!("{}{PLAN}\n\n", chat(false)));
}

#[test]
fn a_supplied_score_replaces_its_stage_and_sets_the_plan() {
    let plan = "<think>\nbpm: 90\ncaption: calm\nduration: 60\nkeyscale: B\u{266d} major\n\
                language: en\ntimesignature: 3\n</think>";
    let opening = "<think>\nbpm: 90\n";
    let mut model = Scripted::new(&[Pass::Text(&plan[opening.len()..]), Pass::Codes(&[1])]);
    let song = run(
        &mut model,
        &SongRequest {
            score: Some("M:3/4\nQ:1/4=90\nK:Bb\nB2d2f2|b".to_string()),
            ..request()
        },
    )
    .expect("song");
    let score = "M:3/4\nQ:1/4=90\nK:Bb\nB2d2f2|\n";
    assert_eq!(song.score.as_deref(), Some(score));
    assert_eq!(song.stages[1].stage, SongStage::Score);
    assert_eq!(song.stages[1].finish, FinishReason::Given);
    assert_eq!(model.starts[0].held, opening);
    let expected = format!("{}{plan}\n<abc>\n{score}</abc>\n\n", chat(true));
    assert_eq!(model.starts[1].prompt, expected);
}

/// The model goes on from each given value written as given, with the same
/// seed, and what it had written counts as its own.
#[test]
fn given_values_are_written_into_the_plan() {
    let mut model = Scripted::new(&[
        // The opening holds the tempo. The key differs, the metre is missing.
        Pass::Text("caption: calm\nduration: 20\nkeyscale: A minor\nlanguage: en\n</think>"),
        Pass::Text("keyscale: A minor\nlanguage: en\n</think>"),
        Pass::Text("language: en\n</think>"),
        Pass::Text("</think>"),
        Pass::Codes(&[1, 2]),
    ]);
    let song = run(
        &mut model,
        &SongRequest {
            bpm: Some(120.0),
            duration: Some(10.0),
            key_scale: Some("D major".to_string()),
            time_signature: Some("3".to_string()),
            ..request()
        },
    )
    .expect("song");
    let held: Vec<&str> = model.starts[..4].iter().map(|s| s.held.as_str()).collect();
    let body = "<think>\nbpm: 120\ncaption: calm\nduration: 10\n";
    assert_eq!(
        held,
        [
            "<think>\nbpm: 120\n",
            body,
            &format!("{body}keyscale: D major\n"),
            &format!("{body}keyscale: D major\nlanguage: en\ntimesignature: 3\n"),
        ]
    );
    assert!(model.starts[..4].iter().all(|start| start.seed == 10));
    // Below 30 seconds stays as asked for.
    assert_eq!(song.condition.duration_seconds, 10.0);
    assert_eq!(song.metadata.duration.as_deref(), Some("10"));
    assert!(song.warnings.is_empty());
}

/// A value that never reads back as given: the plan's first field of that name
/// is right, and a second one, which the metadata takes, is not.
#[test]
fn a_given_value_the_model_never_accepts_ends_in_an_error() {
    let pass = Pass::Text("duration: 99\n</think>");
    let opening = Pass::Text("<think>\nduration: 99\n</think>");
    let passes: Vec<Pass> = (0..5)
        .flat_map(|_| [opening.clone(), pass.clone()])
        .collect();
    let mut model = Scripted::new(&passes);
    let error = run(
        &mut model,
        &SongRequest {
            duration: Some(10.0),
            ..request()
        },
    )
    .expect_err("no plan");
    assert!(error.to_string().contains("second duration"), "{error}");
    assert_eq!(model.starts.len(), 10);
}

#[test]
fn a_given_value_is_forced_a_bounded_number_of_times() {
    // A codec that loses the given value, so no pass ever settles it.
    struct Lossy;
    impl TextCodec for Lossy {
        fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
            Characters.encode(text)
        }
        fn decode(&self, ids: &[i32]) -> Result<String, String> {
            Ok(Characters.decode(ids)?.replace("D major", "D"))
        }
    }
    let passes = vec![Pass::Text("</think>"); 100];
    let mut model = Scripted::new(&passes);
    let request = SongRequest {
        key_scale: Some("D major".to_string()),
        ..request()
    };
    let prepared = Prepared::new(&request).expect("request");
    let error =
        write_song(&mut model, &Lossy, &ids(), &prepared, &mut |_| Ok(())).expect_err("no plan");
    assert!(error.to_string().contains("given values"), "{error}");
    assert_eq!(model.starts.len(), 5 * 8);
}

#[test]
fn an_unusable_plan_is_repeated_with_another_seed() {
    let mut model = Scripted::new(&[
        Pass::Text("bpm: 96\ncaption: \"open\nduration: 60\n</think>"),
        Pass::Text("caption: calm\nlanguage: en\n</think>"),
        Pass::Ended("caption: calm\n"),
        Pass::Forever("a"),
        Pass::Text("caption: n/a\nduration: 60\nlanguage: en\n</think>"),
        Pass::Codes(&[1]),
    ]);
    let song = run(
        &mut model,
        &SongRequest {
            bpm: Some(100.0),
            seed: u64::MAX,
            ..request()
        },
    )
    .expect("song");
    let seeds: Vec<u64> = model.starts.iter().map(|start| start.seed).collect();
    let stride = 1_000_003;
    assert_eq!(
        seeds,
        [
            u64::MAX,
            stride - 1,
            2 * stride - 1,
            3 * stride - 1,
            4 * stride - 1,
            0
        ]
    );
    assert!(
        model.starts[..5]
            .iter()
            .all(|s| s.held == "<think>\nbpm: 100\n")
    );
    assert_eq!(song.warnings.len(), 4);
    // A plan without a caption leaves the request's.
    assert_eq!(song.condition.caption, "calm");
    assert_eq!(song.metadata.caption, None);
}

#[test]
fn five_unusable_plans_are_an_error() {
    let mut model = Scripted::new(&vec![Pass::Ended("no plan"); 5]);
    let error = run(&mut model, &request()).expect_err("no plan");
    assert!(matches!(error, StageError::Generation(_)));
    assert!(error.to_string().contains("5 attempts"), "{error}");
    assert_eq!(model.starts.len(), 5);
}

#[test]
fn a_model_error_is_not_a_bad_plan() {
    let mut model = Scripted::new(&[Pass::Fails]);
    let error = run(&mut model, &request()).expect_err("failed");
    assert!(error.to_string().contains("the device is gone"), "{error}");
    assert_eq!(model.starts.len(), 1);
}

#[test]
fn a_planned_duration_is_kept_between_30_and_600_seconds() {
    for (written, resolved) in [("12", "30"), ("900", "600"), ("-5", "30"), ("61.5", "61.5")] {
        let plan = PLAN.replace("duration: 60", &format!("duration: {written}"));
        let expected = PLAN.replace("duration: 60", &format!("duration: {resolved}"));
        let plan: &'static str = Box::leak(plan.into_boxed_str());
        let mut model = Scripted::new(&[Pass::Text(plan), Pass::Forever("\u{0}")]);
        // Zero is below the music range: the driver must not return it.
        let error = run(&mut model, &request()).expect_err("no music token");
        assert!(error.to_string().contains("not a music token"), "{error}");
        assert_eq!(
            model.starts[1].prompt,
            format!("{}{expected}\n\n", chat(false))
        );
    }
}

/// The plan's duration does not shorten the music; a given one does.
#[test]
fn the_music_ends_at_its_limit() {
    const CODES: &[i32] = &[7; 20_000];
    let song = run(
        &mut Scripted::new(&[Pass::Text(PLAN), Pass::Codes(CODES)]),
        &request(),
    )
    .expect("song");
    assert_eq!(song.codes.len(), 15_000);
    assert_eq!(song.stages[1].finish, FinishReason::Length);
    let song = run(
        &mut Scripted::new(&[
            Pass::Text("<think>\ncaption: calm\nduration: 2\nlanguage: en\n</think>"),
            Pass::Codes(CODES),
        ]),
        &SongRequest {
            duration: Some(2.0),
            ..request()
        },
    )
    .expect("song");
    assert_eq!(song.codes.len(), 50);
}

#[test]
fn the_context_limit_ends_the_music_or_leaves_no_room() {
    const CODES: &[i32] = &[7; 200];
    let prefix = chat(false).len() + PLAN.len() + 2;
    let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Codes(CODES)]);
    model.context = prefix + 100;
    let song = run(&mut model, &request()).expect("song");
    assert_eq!(song.codes.len(), 100);
    assert_eq!(song.stages[1].finish, FinishReason::Length);
    let mut model = Scripted::new(&[Pass::Text(PLAN)]);
    model.context = prefix;
    let error = run(&mut model, &request()).expect_err("no room");
    assert!(error.to_string().contains("no room for music"), "{error}");
}

/// Text of the request's own that leaves no room is refused by field name
/// before the model runs.
#[test]
fn a_request_that_fills_the_context_is_refused_before_the_plan() {
    let supplied = |bars: usize| SongRequest {
        score: Some(format!("K:C\n{}", "CDEF|".repeat(bars))),
        ..request()
    };
    // Everything but the score's bars, and the plan's 1,024 tokens.
    let rest = chat(true).len() + "\n<abc>\nK:C\n\n</abc>\n\n".len() + 1024;
    let most = (24_576 - 1 - rest) / 5;
    let mut model = Scripted::new(&[]);
    let error = run(&mut model, &supplied(most + 1)).expect_err("no room");
    assert!(
        matches!(error, StageError::Request { field: "score", .. }),
        "{error}"
    );
    assert!(model.starts.is_empty());
    // One bar less gets as far as the model.
    let mut model = Scripted::new(&[Pass::Fails]);
    run(&mut model, &supplied(most)).expect_err("failed");
    assert_eq!(model.starts.len(), 1);

    for (caption, field) in [("calm", "lyrics"), ("a longer caption", "caption")] {
        let mut model = Scripted::new(&[]);
        model.context = 100;
        let request = SongRequest {
            caption: caption.to_string(),
            ..request()
        };
        match run(&mut model, &request).expect_err("no room") {
            StageError::Request { field: named, .. } => assert_eq!(named, field),
            other => panic!("{other}"),
        }
    }
}

#[test]
fn a_song_without_music_is_an_error() {
    let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Codes(&[])]);
    let error = run(&mut model, &request()).expect_err("no music");
    assert!(error.to_string().contains("wrote no music"), "{error}");
}

#[test]
fn the_language_comes_from_the_words_the_request_or_the_plan() {
    let unnamed: &str = "<think>\ncaption: calm\nduration: 60\nlanguage: unknown\n</think>";
    let language = |lyrics: &str, requested: Option<&str>, plan: &'static str| {
        let mut model = Scripted::new(&[Pass::Text(plan), Pass::Codes(&[1])]);
        let song = run(
            &mut model,
            &SongRequest {
                lyrics: lyrics.to_string(),
                vocal_language: requested.map(str::to_string),
                ..request()
            },
        );
        (
            song.map(|song| song.condition.vocal_language),
            model.starts.len(),
        )
    };
    assert_eq!(language("words", None, PLAN).0.as_deref(), Ok("en"));
    assert_eq!(language("words", Some("ko"), PLAN).0.as_deref(), Ok("ko"));
    assert_eq!(
        language("words", Some("ko"), unnamed).0.as_deref(),
        Ok("ko")
    );
    for lyrics in ["", "[Verse]\n[Chorus]"] {
        assert_eq!(language(lyrics, Some("ko"), PLAN).0.as_deref(), Ok("zxx"));
        assert_eq!(language(lyrics, None, unnamed).0.as_deref(), Ok("zxx"));
    }
    // Neither: an error that names the field, before any music is written.
    let (error, starts) = language("words", None, unnamed);
    assert!(matches!(
        error,
        Err(StageError::Request {
            field: "vocal_language",
            ..
        })
    ));
    assert_eq!(starts, 1);
}

#[test]
fn token_layouts_the_stages_cannot_use_are_refused() {
    let lookup = |token: &str| match token {
        "<|endoftext|>" => Some(100),
        "<|im_end|>" => Some(102),
        _ => token
            .trim_matches(|c| c == '<' || c == '|' || c == '>')
            .parse::<i32>()
            .ok()
            .filter(|&code| code < MUSIC_CODES)
            .map(|code| 110 + code),
    };
    assert_eq!(TokenIds::read(lookup).expect("ids").stops, [100, 102]);
    let gap = |token: &str| lookup(token).map(|id| if id > 1000 { id + 1 } else { id });
    assert!(
        TokenIds::read(gap)
            .expect_err("a gap")
            .contains("consecutive")
    );
    let swapped = |token: &str| {
        lookup(token).map(|id| match id {
            610 => 611,
            611 => 610,
            id => id,
        })
    };
    assert!(
        TokenIds::read(swapped)
            .expect_err("two codes swapped")
            .contains("consecutive")
    );
    let high = |token: &str| match token {
        "<|00000|>" => Some(i32::MAX),
        _ => lookup(token),
    };
    assert!(TokenIds::read(high).expect_err("too high").contains("high"));
    let missing = |token: &str| lookup(token).filter(|&id| id != 102);
    assert!(
        TokenIds::read(missing)
            .expect_err("missing")
            .contains("<|im_end|>")
    );
    let order = |token: &str| lookup(token).map(|id| if id == 102 { 99 } else { id });
    assert!(TokenIds::read(order).expect_err("order").contains("order"));
}

/// The callback sees every evaluation, the prefill first, and its error ends
/// the song at once; a cancelled plan is not repeated.
#[test]
fn a_caller_cancels_before_any_evaluation() {
    let prepared = Prepared::new(&request()).expect("request");
    for (stage, tokens) in [
        (SongStage::Plan, 0),
        (SongStage::Plan, 4),
        (SongStage::Music, 2),
    ] {
        let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Codes(&[1, 2, 3])]);
        let last = (stage, tokens);
        let mut seen = Vec::new();
        let error = write_song(&mut model, &Characters, &ids(), &prepared, &mut |point| {
            seen.push((point.stage, point.tokens));
            if seen.last() == Some(&last) {
                return Err(StageError::Cancelled);
            }
            Ok(())
        })
        .expect_err("cancelled");
        assert_eq!(error, StageError::Cancelled);
        assert_eq!(seen.last(), Some(&last));
        let of_stage = seen.iter().filter(|point| point.0 == stage).count();
        assert_eq!(of_stage, tokens + 1);
    }
}

/// While the music stage runs, the caller gets the codes and the condition the
/// finished song has.
#[test]
fn the_music_can_be_followed_while_it_is_written() {
    let prepared = Prepared::new(&request()).expect("request");
    let mut model = Scripted::new(&[Pass::Text(PLAN), Pass::Codes(&[1, 2, 3])]);
    let (mut codes, mut conditions) = (Vec::new(), Vec::new());
    let song = write_song(&mut model, &Characters, &ids(), &prepared, &mut |point| {
        assert_eq!(point.music.is_some(), point.stage == SongStage::Music);
        if let Some(music) = point.music {
            codes.extend(music.codes_from(codes.len())?);
            assert_eq!(codes.len(), point.tokens);
            assert_eq!(music.codes_from(point.tokens + 1), Ok(Vec::new()));
            conditions.push(music.condition.clone());
        }
        Ok(())
    })
    .expect("a song");
    assert_eq!(codes, song.codes);
    assert_eq!(codes, [1, 2, 3]);
    assert_eq!(conditions, vec![song.condition; 4]);
}
