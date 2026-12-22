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

//! The directories of an ACE-Music checkpoint and the files each needs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use mlxcel_core::weights::weight_footprint_bytes;
use serde_json::Value;

use super::LOOP_DEPTHS;
use super::dit::TextEncoderPrecision;
use super::stages::{DRAFTER_DIR, DraftOptions, check_drafter};
use crate::models::ace_music_loop::LmShape;
use crate::musicgen::registry::MusicLoadOptions;

/// Both published repositories have it, so it is the default.
const DEFAULT_LM: &str = "lm";
/// Language model directories this runtime reads. The 8-bit conversion holds
/// only the first, at 8 bits.
const LMS: [&str; 3] = [DEFAULT_LM, "lm-mlx-8bit", "lm-mlx-4bit"];
/// The same model in quantizations that only vLLM reads.
const VLLM_LMS: [&str; 4] = ["lm-int8", "lm-int4", "lm-fp8", "lm-mxfp8"];

/// A checkpoint with every file in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Checkpoint {
    pub lm: PathBuf,
    pub dit: PathBuf,
    pub decoder: PathBuf,
    /// The drafter and how to draft, unless the options turn it off or the
    /// checkpoint has none.
    pub drafter: Option<(PathBuf, DraftOptions)>,
}

impl Checkpoint {
    /// Pick the language model and look for every file the three models need.
    ///
    /// # Errors
    ///
    /// On a language model, a loop depth or a draft setting this runtime does
    /// not have, and on missing files, all of them in one message.
    pub(super) fn open(root: &Path, options: &MusicLoadOptions) -> Result<Self> {
        if let Some(depth) = options.loop_depth
            && !LOOP_DEPTHS.contains(&depth)
        {
            bail!(
                "the loop depth must be {} to {}, got {depth}",
                LOOP_DEPTHS.start(),
                LOOP_DEPTHS.end()
            );
        }
        // A drafter nobody asked for is used when it is there.
        let asked = options.draft.is_some();
        let draft = match &options.draft {
            Some(setting) => DraftOptions::parse(setting).map_err(anyhow::Error::msg)?,
            None => has_drafter(root).then(DraftOptions::default),
        };
        let lm = pick_lm(root, options.lm_variant.as_deref())?;
        let mut missing = Vec::new();
        let mut need = |name: String| {
            if !root.join(&name).is_file() {
                missing.push(name);
            }
        };
        for file in [
            "config.json",
            "tokenizer.json",
            "loop/config.json",
            "loop/weights.safetensors",
        ] {
            need(format!("{lm}/{file}"));
        }
        for shard in weight_files(&root.join(lm))? {
            need(format!("{lm}/{shard}"));
        }
        for file in [
            "dit/config.json",
            "dit/weights.safetensors",
            "dit/tokenizer/tokenizer.json",
            "decoder/config.json",
            "decoder/weights.safetensors",
        ] {
            need(file.to_string());
        }
        if draft.is_some() {
            need(format!("{DRAFTER_DIR}/config.json"));
            for shard in weight_files(&root.join(DRAFTER_DIR))? {
                need(format!("{DRAFTER_DIR}/{shard}"));
            }
        }
        if !missing.is_empty() {
            bail!(
                "the ACE-Music checkpoint {} is incomplete, missing: {}",
                root.display(),
                missing.join(", ")
            );
        }
        let mut checkpoint = Self {
            lm: root.join(lm),
            dit: root.join("dit"),
            decoder: root.join("decoder"),
            drafter: None,
        };
        if let Some(mut draft) = draft {
            let dir = root.join(DRAFTER_DIR);
            let fits = LmShape::read(&checkpoint.lm, options.loop_depth)
                .and_then(|lm| check_drafter(&dir, &draft, lm))
                // The memory estimate needs it.
                .and_then(|()| {
                    weight_footprint_bytes(&dir)
                        .map(drop)
                        .ok_or_else(|| "drafter: cannot read the size of its weights".to_string())
                });
            match fits {
                Ok(()) => {
                    // At the language model's precision, as upstream.
                    draft.bits = match checkpoint.precision()? {
                        TextEncoderPrecision::Bf16 => None,
                        TextEncoderPrecision::Bits8 => Some(8),
                        TextEncoderPrecision::Bits4 => Some(4),
                    };
                    checkpoint.drafter = Some((dir, draft));
                }
                Err(error) if asked => bail!("{error}"),
                Err(error) => tracing::warn!("ACE-Music runs without drafting: {error}"),
            }
        }
        Ok(checkpoint)
    }

    /// The precision of the language model, which the DiT's text encoders
    /// share. Read from the language model's own config: the root config of a
    /// conversion still names the original's.
    pub(super) fn precision(&self) -> Result<TextEncoderPrecision> {
        let path = self.lm.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let text = crate::models::sanitize_config_json(&text);
        let config: Value = serde_json::from_str(&text)
            .with_context(|| format!("cannot parse {}", path.display()))?;
        let Some(quantization) = config.get("quantization") else {
            return Ok(TextEncoderPrecision::Bf16);
        };
        match quantization.get("bits").and_then(Value::as_u64) {
            Some(8) => Ok(TextEncoderPrecision::Bits8),
            Some(4) => Ok(TextEncoderPrecision::Bits4),
            _ => bail!(
                "{} declares a quantization other than 4 or 8 bits, which the text encoders \
                 cannot follow",
                path.display()
            ),
        }
    }
}

/// Whether every file of the drafter is there. One that is there in part is
/// passed over with a warning, since nobody asked for it.
fn has_drafter(root: &Path) -> bool {
    let dir = root.join(DRAFTER_DIR);
    if !dir.join("config.json").is_file() {
        return false;
    }
    let problem = match weight_files(&dir) {
        Ok(shards) => shards
            .into_iter()
            .find(|shard| !dir.join(shard).is_file())
            .map(|shard| format!("{DRAFTER_DIR}/{shard} is missing")),
        Err(error) => Some(format!("{DRAFTER_DIR}: {error:#}")),
    };
    if let Some(problem) = &problem {
        tracing::warn!("ACE-Music runs without drafting: {problem}");
    }
    problem.is_none()
}

fn pick_lm(root: &Path, requested: Option<&str>) -> Result<&'static str> {
    let name = requested.unwrap_or(DEFAULT_LM);
    if VLLM_LMS.contains(&name) {
        bail!(
            "{name} is in a vLLM format, which mlxcel cannot run; {}",
            usable(root)
        );
    }
    match LMS.into_iter().find(|lm| *lm == name) {
        // A missing default is reported file by file.
        Some(lm) if lm == DEFAULT_LM || root.join(lm).is_dir() => Ok(lm),
        Some(lm) => bail!("this checkpoint has no {lm}; {}", usable(root)),
        None => bail!("unknown language model {name:?}; {}", usable(root)),
    }
}

/// The language models of `root` that this runtime can run.
fn usable(root: &Path) -> String {
    let present: Vec<_> = LMS
        .into_iter()
        .filter(|lm| root.join(lm).is_dir())
        .collect();
    match present.as_slice() {
        [] => "the checkpoint has none that it can".to_string(),
        present => format!("usable here: {}", present.join(", ")),
    }
}

/// The weight files the Qwen 3.5 loader reads from `dir`: the index's shards,
/// else any safetensors file, else the name to ask for. A shard name that is
/// not a plain filename (a path separator, an absolute path or `.`) is
/// refused before any path probe reaches outside `dir` (#4206).
fn weight_files(dir: &Path) -> Result<Vec<String>> {
    if let Some(shards) =
        mlxcel_core::weights::parse_shard_index(dir).map_err(anyhow::Error::msg)?
    {
        if let Some(bad) = shards
            .iter()
            .find(|shard| !mlxcel_model_spec::shard::is_plain_shard_name(shard))
        {
            bail!(
                "the weight index of {} names {bad:?}, which is not a plain shard filename",
                dir.display()
            );
        }
        return Ok(shards);
    }
    let single = "model.safetensors".to_string();
    let any = std::fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.flatten().any(|entry| {
            let path = entry.path();
            path.extension().is_some_and(|e| e == "safetensors") && path.is_file()
        })
    });
    Ok(if any { Vec::new() } else { vec![single] })
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
