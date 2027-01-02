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

//! MIR: a model trained from scratch whose one set of weights decodes
//! autoregressively, by block diffusion, and by self-speculation. The supported
//! checkpoint, `lablup/MIR-11B-preview`, uses the DeepSeek-V4 architecture.
//!
//! The checkpoint declares `model_type: deepseek_v4` and loads as
//! [`DeepSeekV4Model`](crate::models::DeepSeekV4Model); nothing in its config
//! marks it as a diffusion model, so [`is_mir_checkpoint`] recognizes it by
//! its vocabulary. Autoregressive decoding is the default and runs through
//! the ordinary engine and scheduler. The other two modes are opt-in and run
//! the model-owned loops in [`generate`], greedy only, over the read-only
//! passes of `deepseek_v4_canvas.rs`.
//!
//! The decode semantics are ported from the checkpoint repository's
//! `inference/serving_ext`
//! (<https://huggingface.co/lablup/MIR-11B-preview>, by Lablup Inc.,
//! Apache License 2.0). See the top-level NOTICE.

pub mod generate;

use std::path::Path;

use serde::Deserialize;

use super::nemotron_labs_diffusion::NldGenerationMode;

pub use generate::{MirGenerateOptions, MirGenerationStats, MirStepTrace};

/// `[MASK]` in MIR's tokenizer. Block slot `k` is masked with the id `1 + k`
/// above it, which the tokenizer does not define; none of these ids is ever
/// generated or decoded.
pub const MASK_TOKEN_ID: i32 = 151_669;
/// MIR's `vocab_size`.
pub const VOCAB_SIZE: usize = 151_936;
/// Block length the checkpoint is served with.
pub const DEFAULT_BLOCK_LENGTH: usize = 16;
/// Default block length of self-speculation on Metal.
///
/// The verification decides every token, so the length changes the speed only:
/// a longer block has more tokens accepted per round, and costs more per pass.
/// On an M3 Ultra with a bf16 checkpoint 8 beats 16 and 32. It is level with 6
/// over all prompts, and code is 7% slower at 6 (#4633).
/// `scripts/bench_mir_modes.py` measures another device.
pub const METAL_SPECULATIVE_BLOCK_LENGTH: usize = 8;
/// The same for a quantized checkpoint. Reading its weights takes less of a
/// pass, so the slots of a block weigh more and a shorter one is faster.
pub const METAL_QUANTIZED_SPECULATIVE_BLOCK_LENGTH: usize = 6;

/// The block length `mode` uses on this device when none is asked for.
/// `quantized` is [`DeepSeekV4Model::is_quantized`].
///
/// [`DeepSeekV4Model::is_quantized`]: crate::models::deepseek_v4::DeepSeekV4Model::is_quantized
pub fn default_block_length(mode: NldGenerationMode, quantized: bool) -> usize {
    let apple_gpu = mlxcel_core::metal_is_available() && mlxcel_core::default_device_is_gpu();
    if mode != NldGenerationMode::LinearSpeculative || !apple_gpu {
        DEFAULT_BLOCK_LENGTH
    } else if quantized {
        METAL_QUANTIZED_SPECULATIVE_BLOCK_LENGTH
    } else {
        METAL_SPECULATIVE_BLOCK_LENGTH
    }
}

/// The block lengths of the diffusion mode: those MIR was trained with, since
/// a block's tokens are the answer.
pub const BLOCK_LENGTHS: [usize; 3] = [8, 16, 32];
/// The block lengths of self-speculation. The verification decides every
/// token, so a length MIR was not trained with is safe too.
pub const SPECULATIVE_BLOCK_LENGTHS: [usize; 4] = [6, 8, 16, 32];

/// Refuse a block length `mode` does not decode in.
///
/// Used by: the decode loops, `mlxcel generate`, and server and router startup.
pub fn check_block_length(mode: NldGenerationMode, length: usize) -> Result<(), String> {
    let (lengths, names) = if mode == NldGenerationMode::LinearSpeculative {
        (&SPECULATIVE_BLOCK_LENGTHS[..], "6, 8, 16 or 32")
    } else {
        (&BLOCK_LENGTHS[..], "8, 16 or 32")
    };
    if lengths.contains(&length) {
        return Ok(());
    }
    Err(format!(
        "MIR: the block length of --generation-mode {} must be {names}, got {length}",
        mode.name()
    ))
}

/// Parse `--diffusion-block-length`. The mode is not known yet, so this takes
/// every length some mode decodes in; [`check_block_length`] does the rest.
///
/// Used by: `mlxcel generate`, `mlxcel serve`, `mlxcel-server`.
pub fn parse_block_length(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|length| SPECULATIVE_BLOCK_LENGTHS.contains(length))
        .ok_or_else(|| "must be 6 (linear_speculative only), 8, 16 or 32".to_string())
}

/// The longest block, and the number of per-slot mask ids.
pub const MAX_BLOCK_LENGTH: usize = 32;
/// Default confidence at which a denoising pass fills a slot.
pub const DEFAULT_THRESHOLD: f32 = 0.9;
/// Extra passes that may rewrite a filled block when editing is on.
pub const EDIT_PASSES: usize = 2;

const _: () = assert!(MASK_TOKEN_ID as usize + MAX_BLOCK_LENGTH < VOCAB_SIZE);

/// Whether `model_dir` holds a MIR checkpoint: a DeepSeek-V4 config with
/// MIR's vocabulary size whose tokenizer defines `[MASK]` at
/// [`MASK_TOKEN_ID`]. Anything unreadable is not one; loading then reports
/// the real error.
///
/// Used by: DeepSeek-V4 loading, and the CLI and server validation of
/// `--generation-mode`.
pub fn is_mir_checkpoint(model_dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Config {
        model_type: Option<String>,
        vocab_size: Option<usize>,
    }
    #[derive(Deserialize)]
    struct Tokenizer {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
    }
    #[derive(Deserialize)]
    struct AddedToken {
        id: i64,
        content: String,
    }

    // The config settles it for every other checkpoint, so the (large)
    // tokenizer is read for a likely MIR only.
    let Ok(config) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let config = crate::models::sanitize_config_json(&config);
    let Ok(config) = serde_json::from_str::<Config>(&config) else {
        return false;
    };
    if config.model_type.as_deref() != Some("deepseek_v4") || config.vocab_size != Some(VOCAB_SIZE)
    {
        return false;
    }
    std::fs::read(model_dir.join("tokenizer.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Tokenizer>(&bytes).ok())
        .is_some_and(|tokenizer| {
            tokenizer
                .added_tokens
                .iter()
                .any(|t| t.id == i64::from(MASK_TOKEN_ID) && t.content == "[MASK]")
        })
}

#[cfg(test)]
#[path = "tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "real_checkpoint_tests.rs"]
mod real_checkpoint;
