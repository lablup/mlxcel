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

//! CLI handler for `mlxcel generate-music`.
//!
//! Writes one song as a WAV file. Everything model-independent lives in
//! `mlxcel::musicgen`, which the `POST /v1/audio/music` route uses too.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use mlxcel::audio::encode_wav_pcm16;
use mlxcel::audio::loudness::ABSOLUTE_GATE_LUFS;
use mlxcel::cli::style;
use mlxcel::downloader::resolve_model_source;
use mlxcel::execution::memory_estimate::{enforce_preflight, format_pipeline_estimate};
use mlxcel::imagegen::run::{prepare_output_dir, random_seed};
use mlxcel::initialize_runtime_checked;
use mlxcel::musicgen::{
    FAMILIES, GeneratedMusic, InvalidMusicRequest, MusicFamily, MusicField, MusicLoadOptions,
    MusicRequest, resolve_family, run_request, validate_request,
};

/// What to try when the estimate does not fit.
const REMEDIATION: &str = "a shorter --duration, a smaller --loop-depth or a smaller --lm-variant.";

/// Arguments for the `mlxcel generate-music` subcommand.
#[derive(clap::Args, Debug)]
pub(crate) struct GenerateMusicArgs {
    /// Music checkpoint: a local directory or a HuggingFace `owner/name`.
    #[arg(short, long, value_name = "PATH_OR_REPO_ID")]
    pub(crate) model: PathBuf,

    /// Description of the song: style, instruments, mood.
    #[arg(short, long, value_name = "TEXT")]
    pub(crate) prompt: String,

    /// Lyrics, with section tags such as `[Verse]`. Without lyrics the song is
    /// an instrumental.
    #[arg(long, value_name = "TEXT", conflicts_with = "lyrics_file")]
    pub(crate) lyrics: Option<String>,

    /// Read the lyrics from a UTF-8 text file.
    #[arg(long, value_name = "PATH")]
    pub(crate) lyrics_file: Option<PathBuf>,

    /// Length in seconds, up to 600. The model decides when omitted, and it may
    /// end the song earlier.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) duration: Option<f64>,

    /// Tempo in beats per minute.
    #[arg(long, value_name = "BPM")]
    pub(crate) bpm: Option<f64>,

    /// Key, such as `F# minor`.
    #[arg(long, value_name = "KEY")]
    pub(crate) key: Option<String>,

    /// Beats per bar, such as `4` or `3`.
    #[arg(long, value_name = "N")]
    pub(crate) time_signature: Option<String>,

    /// Language code of the lyrics, such as `en`. Taken from the model's plan
    /// when omitted.
    #[arg(long, value_name = "CODE")]
    pub(crate) language: Option<String>,

    /// Seed for a repeatable song. A random 32-bit seed is used, and printed,
    /// when omitted.
    #[arg(long, value_name = "N")]
    pub(crate) seed: Option<u64>,

    /// Skip the score the model writes before the music.
    #[arg(long, conflicts_with = "score_file")]
    pub(crate) no_score: bool,

    /// Play the ABC score in this file instead of one the model writes.
    #[arg(long, value_name = "PATH")]
    pub(crate) score_file: Option<PathBuf>,

    /// How often the language model repeats its loop: 1, 2 or 3. More passes
    /// take more time and memory. Defaults to the checkpoint's setting, 2.
    #[arg(long, value_name = "N")]
    pub(crate) loop_depth: Option<usize>,

    /// Language model directory, for a checkpoint that has several. An unknown
    /// name is answered with the ones it has.
    #[arg(long, value_name = "NAME")]
    pub(crate) lm_variant: Option<String>,

    /// Draft tokens ahead with the checkpoint's drafter: `on`, `off`, or a
    /// length per stage such as `plan=4,score=8,music=3`, 0 to 8 each. Defaults
    /// to on when the checkpoint has a drafter that fits. Faster, but a seed
    /// can give another song than with `off`. A drafter that cannot be used is
    /// an error when you ask for it, and a warning when you do not.
    #[arg(long, value_name = "SETTING")]
    pub(crate) draft: Option<String>,

    /// Solver intervals, 1 to 100. Defaults to 15.
    #[arg(long, value_name = "N")]
    pub(crate) steps: Option<u32>,

    /// Output WAV path. Defaults to outputs/music-<seed>.wav.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) output: Option<PathBuf>,

    /// Estimate the memory first; abort when the song will not fit.
    #[arg(long, default_value_t = false)]
    pub(crate) estimate_memory: bool,

    /// Continue when `--estimate-memory` says the song will not fit.
    #[arg(long = "force", alias = "no-memory-check", default_value_t = false)]
    pub(crate) force_memory: bool,
}

fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))
}

fn build_request(args: &GenerateMusicArgs, seed: u64) -> Result<MusicRequest> {
    let mut request = MusicRequest::new(args.prompt.clone(), seed);
    request.lyrics = match &args.lyrics_file {
        Some(path) => read_text(path)?,
        None => args.lyrics.clone().unwrap_or_default(),
    };
    request.duration = args.duration;
    request.bpm = args.bpm;
    request.key = args.key.clone();
    request.time_signature = args.time_signature.clone();
    request.language = args.language.clone();
    request.use_score = !args.no_score;
    request.score = args.score_file.as_deref().map(read_text).transpose()?;
    request.steps = args.steps;
    Ok(request)
}

/// The option behind a request field.
fn option_name(field: MusicField) -> &'static str {
    match field {
        MusicField::Prompt => "--prompt",
        MusicField::Lyrics => "--lyrics",
        MusicField::Duration => "--duration",
        MusicField::Bpm => "--bpm",
        MusicField::Key => "--key",
        MusicField::TimeSignature => "--time-signature",
        MusicField::Language => "--language",
        MusicField::Score => "--score-file",
        MusicField::Steps => "--steps",
    }
}

fn invalid(error: InvalidMusicRequest) -> anyhow::Error {
    anyhow::anyhow!("invalid {}: {}", option_name(error.field), error.reason)
}

/// Run the `mlxcel generate-music` subcommand.
pub(crate) fn run_generate_music(args: GenerateMusicArgs) -> Result<()> {
    run_generate_music_with(args, FAMILIES)
}

/// [`run_generate_music`] against an explicit family table, so tests can drive
/// the whole command with a stub family.
fn run_generate_music_with(args: GenerateMusicArgs, families: &[MusicFamily]) -> Result<()> {
    let seed = args.seed.unwrap_or_else(random_seed);
    let request = build_request(&args, seed)?;
    let options = MusicLoadOptions {
        lm_variant: args.lm_variant.clone(),
        loop_depth: args.loop_depth,
        draft: args.draft.clone(),
    };
    let root = resolve_model_source(&args.model)?;

    // All of this needs neither the device nor the weights.
    let family = resolve_family(&root, &options, families)?;
    validate_request(family, &request).map_err(invalid)?;
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("outputs/music-{seed}.wav")));
    if output.is_dir() {
        bail!("--output {} is a directory", output.display());
    }
    prepare_output_dir(&output)?;
    if args.estimate_memory {
        let estimate = (family.estimate_memory)(&root, &options, request.duration)?;
        let title = root.display().to_string();
        println!("{}", format_pipeline_estimate(&title, &estimate));
        enforce_preflight(&estimate, args.force_memory, REMEDIATION)?;
    }

    let _runtime = initialize_runtime_checked()?;
    // Before the long work, so that an interrupted run can be repeated.
    println!("seed: {seed}");
    let mut model = (family.load)(&root, &options)?;
    let mut stage = "";
    let music = run_request(model.as_mut(), &request, &mut |point| {
        if point.stage != stage {
            stage = point.stage;
            eprintln!("{stage} ...");
        }
        Ok(())
    })
    .map_err(|error| match error {
        mlxcel::musicgen::MusicError::Invalid(error) => invalid(error),
        error => error.into(),
    })?;

    let song = &music.output;
    let wav = encode_wav_pcm16(&song.samples, song.sample_rate, song.channels);
    std::fs::write(&output, wav).with_context(|| format!("cannot write {}", output.display()))?;
    print!("{}", report(&music, style::stdout_color()));
    println!(
        "peak memory: {:.2} GiB",
        mlxcel_core::memory::peak_memory() as f64 / f64::from(1u32 << 30)
    );
    println!("saved {}", output.display());
    Ok(())
}

/// What the run made, as text. The plan and the score are generated, so only
/// the warnings take color.
fn report(music: &GeneratedMusic, color: bool) -> String {
    use std::fmt::Write as _;
    let song = &music.output;
    let mut text = format!("plan:\n{}\n", song.plan);
    if let Some(score) = &song.score {
        let _ = writeln!(text, "score:\n{score}");
    }
    for warning in &song.warnings {
        let _ = writeln!(
            text,
            "{}",
            style::label(&format!("warning: {warning}"), color)
        );
    }
    let _ = writeln!(text, "music tokens: {}", song.tokens.len());
    for stage in &song.stages {
        let _ = write!(
            text,
            "{}: {} {} in {:.2} s",
            stage.name,
            stage.count,
            stage.unit,
            stage.elapsed.as_secs_f64()
        );
        if let Some(drafts) = &stage.drafts {
            let _ = write!(
                text,
                ", {} draft rounds, {:.2} of {:.2} drafts accepted per round",
                drafts.rounds,
                drafts.accepted as f64 / drafts.rounds as f64,
                drafts.drafted as f64 / drafts.rounds as f64
            );
        }
        text.push('\n');
    }
    let samples = song.samples.len() / usize::from(song.channels);
    let _ = writeln!(
        text,
        "audio: {samples} samples per channel, {:.2} s, {} Hz, {} channels",
        samples as f64 / f64::from(song.sample_rate),
        song.sample_rate,
        song.channels
    );
    let measured = match music.level.loudness {
        Some(loudness) => format!("{loudness:.2} LUFS"),
        None => format!("below {ABSOLUTE_GATE_LUFS} LUFS"),
    };
    let _ = writeln!(
        text,
        "measured loudness: {measured}, gain: {:.4}",
        music.level.gain
    );
    text
}

#[cfg(test)]
#[path = "generate_music_tests.rs"]
mod tests;
