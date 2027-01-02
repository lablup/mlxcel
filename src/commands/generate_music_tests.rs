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

use clap::Parser;

use super::*;
use mlxcel::musicgen::{DraftCounts, MusicLimits, MusicOutput, MusicStage};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    args: GenerateMusicArgs,
}

fn parse(extra: &[&str]) -> Result<GenerateMusicArgs, clap::Error> {
    let line = [&["music", "-m", "/nonexistent", "-p", "a song"], extra].concat();
    Cli::try_parse_from(line).map(|cli| cli.args)
}

/// A family whose weights must never be loaded.
const UNLOADABLE: MusicFamily = MusicFamily {
    name: "stub",
    matches: |config| config.contains_key("stub"),
    limits: MusicLimits {
        text_characters: 20,
        duration: 1.0..=9.0,
        bpm: 10.0..=20.0,
        score_bytes: 8,
        steps: 2..=3,
    },
    check_request: |request| match request.key.as_deref() {
        Some("H") => Err(InvalidMusicRequest::new(MusicField::Key, "no such key")),
        _ => Ok(()),
    },
    check_checkpoint: |_, options| match options.loop_depth {
        Some(4) => bail!("no depth 4"),
        _ => Ok(()),
    },
    estimate_memory: |_, _, duration| bail!("estimated for {duration:?}"),
    load: |_, _| panic!("the model must not load"),
};

/// Run the command against [`UNLOADABLE`] and return its error.
fn refusal(dir: &Path, extra: &[&str]) -> String {
    std::fs::write(dir.join("config.json"), r#"{"stub": 1}"#).expect("write");
    let mut args = parse(extra).expect("parse");
    args.model = dir.to_path_buf();
    if args.output.is_none() {
        args.output = Some(dir.join("song.wav"));
    }
    run_generate_music_with(args, &[UNLOADABLE])
        .expect_err("must be refused")
        .to_string()
}

#[test]
fn options_become_the_request() {
    let dir = tempfile::tempdir().expect("a directory");
    let (lyrics, score) = (dir.path().join("l.txt"), dir.path().join("s.abc"));
    std::fs::write(&lyrics, "la").expect("write");
    std::fs::write(&score, "X:1").expect("write");
    let args = parse(&[
        "--lyrics-file",
        lyrics.to_str().expect("utf-8"),
        "--score-file",
        score.to_str().expect("utf-8"),
        "--duration",
        "12.5",
        "--bpm",
        "90",
        "--key",
        "A minor",
        "--time-signature",
        "3",
        "--language",
        "en",
        "--steps",
        "8",
    ])
    .expect("parse");
    let expected = MusicRequest {
        prompt: "a song".into(),
        lyrics: "la".into(),
        duration: Some(12.5),
        bpm: Some(90.0),
        key: Some("A minor".into()),
        time_signature: Some("3".into()),
        language: Some("en".into()),
        use_score: true,
        score: Some("X:1".into()),
        steps: Some(8),
        seed: 4,
    };
    assert_eq!(build_request(&args, 4).expect("build"), expected);

    let plain = build_request(&parse(&["--no-score"]).expect("parse"), 4).expect("build");
    assert_eq!(
        plain,
        MusicRequest {
            use_score: false,
            ..MusicRequest::new("a song", 4)
        }
    );
}

#[test]
fn exclusive_options_conflict_and_the_prompt_is_required() {
    for pair in [
        ["--lyrics", "x", "--lyrics-file", "y"].as_slice(),
        &["--no-score", "--score-file", "y"],
    ] {
        let error = parse(pair).expect_err("a conflict");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }
    assert!(Cli::try_parse_from(["music", "-m", "x"]).is_err());
}

#[test]
fn a_bad_request_fails_before_the_model_loads_and_names_the_option() {
    let dir = tempfile::tempdir().expect("a directory");
    let score = dir.path().join("long.abc");
    std::fs::write(&score, "123456789").expect("write");
    let score = score.to_str().expect("utf-8");
    let long = "x".repeat(15);
    for (extra, option) in [
        (["--prompt", " "], "--prompt"),
        (["--lyrics", &long], "--prompt"),
        (["--duration", "0.5"], "--duration"),
        (["--duration", "nan"], "--duration"),
        (["--duration", "9.5"], "--duration"),
        (["--bpm", "9"], "--bpm"),
        (["--bpm", "21"], "--bpm"),
        (["--steps", "1"], "--steps"),
        (["--steps", "4"], "--steps"),
        (["--score-file", score], "--score-file"),
        (["--key", "H"], "--key"),
    ] {
        // `--prompt` is given once already.
        let text = if extra[0] == "--prompt" {
            std::fs::write(dir.path().join("config.json"), r#"{"stub": 1}"#).expect("write");
            let mut args = parse(&[]).expect("parse");
            args.prompt = extra[1].to_string();
            args.model = dir.path().to_path_buf();
            run_generate_music_with(args, &[UNLOADABLE])
                .expect_err("must be refused")
                .to_string()
        } else {
            refusal(dir.path(), &extra)
        };
        assert!(
            text.starts_with(&format!("invalid {option}: ")),
            "{extra:?}: {text}"
        );
    }
}

#[test]
fn a_bad_checkpoint_output_or_estimate_fails_before_the_model_loads() {
    let dir = tempfile::tempdir().expect("a directory");
    assert_eq!(refusal(dir.path(), &["--loop-depth", "4"]), "no depth 4");
    let directory = dir.path().to_str().expect("utf-8").to_string();
    assert!(refusal(dir.path(), &["-o", &directory]).contains("is a directory"));
    assert_eq!(
        refusal(dir.path(), &["--estimate-memory", "--duration", "5"]),
        "estimated for Some(5.0)"
    );
    let args = parse(&["--lyrics-file", "/nonexistent/lyrics"]).expect("parse");
    let error = run_generate_music_with(args, &[UNLOADABLE]).expect_err("no such file");
    assert!(error.to_string().contains("/nonexistent/lyrics"), "{error}");
}

#[test]
fn every_error_names_an_option_the_command_has() {
    use clap::CommandFactory;
    let command = Cli::command();
    for field in [
        MusicField::Prompt,
        MusicField::Lyrics,
        MusicField::Duration,
        MusicField::Bpm,
        MusicField::Key,
        MusicField::TimeSignature,
        MusicField::Language,
        MusicField::Score,
        MusicField::Steps,
    ] {
        let option = option_name(field);
        let long = option.strip_prefix("--").expect("a long option");
        assert!(
            command
                .get_arguments()
                .any(|arg| arg.get_long() == Some(long)),
            "{option} is not an option of the command"
        );
        let error = invalid(InvalidMusicRequest::new(field, "r")).to_string();
        assert_eq!(error, format!("invalid {option}: r"));
    }
}

#[test]
fn the_language_model_and_loop_depth_reach_the_checkpoint_check() {
    // Reports what it was asked for, without a model.
    const ASKED: MusicFamily = MusicFamily {
        check_checkpoint: |_, options| {
            bail!(
                "asked for {:?} at {:?} with {:?}",
                options.lm_variant,
                options.loop_depth,
                options.draft
            )
        },
        ..UNLOADABLE
    };
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(dir.path().join("config.json"), r#"{"stub": 1}"#).expect("write");
    let mut args = parse(&[
        "--lm-variant",
        "lm-mlx-4bit",
        "--loop-depth",
        "3",
        "--draft",
        "on",
    ])
    .expect("parse");
    args.model = dir.path().to_path_buf();
    let error = run_generate_music_with(args, &[ASKED]).expect_err("must be refused");
    assert_eq!(
        error.to_string(),
        r#"asked for Some("lm-mlx-4bit") at Some(3) with Some("on")"#
    );
}

#[test]
fn the_report_holds_what_was_made() {
    let mut music = GeneratedMusic {
        output: MusicOutput {
            samples: vec![0.0; 96_000],
            sample_rate: 48_000,
            channels: 2,
            plan: "the plan".into(),
            score: Some("K:C".into()),
            tokens: vec![1, 2, 3],
            stages: vec![MusicStage {
                name: "music",
                count: 3,
                unit: "tokens",
                elapsed: std::time::Duration::from_millis(1500),
                drafts: Some(DraftCounts {
                    rounds: 2,
                    drafted: 6,
                    accepted: 1,
                }),
            }],
            warnings: vec!["repeated".into()],
        },
        seed: 9,
        level: mlxcel::audio::loudness::LoudnessGain {
            loudness: Some(-14.336),
            gain: 0.825_6,
        },
    };
    let text = report(&music, false);
    assert_eq!(
        text,
        "plan:\nthe plan\nscore:\nK:C\nwarning: repeated\nmusic tokens: 3\n\
         music: 3 tokens in 1.50 s, 2 draft rounds, 0.50 of 3.00 drafts accepted per \
         round\naudio: 48000 samples per channel, 1.00 s, 48000 Hz, \
         2 channels\nmeasured loudness: -14.34 LUFS, gain: 0.8256\n"
    );
    music.level.loudness = None;
    music.level.gain = 1.0;
    let silent = report(&music, false);
    assert_eq!(
        silent.lines().last(),
        Some("measured loudness: below -70 LUFS, gain: 1.0000")
    );
}
