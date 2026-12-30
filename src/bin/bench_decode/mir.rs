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

//! MIR's model-owned loops for both benchmark passes.
use super::{Args, LoadedModel, NldGenerationMode as Mode, phase_marks};
use anyhow::{Result, anyhow, ensure};
use mlxcel::models::mir::{MirGenerateOptions, default_block_length};
use mlxcel_core::generate::decode_tok_per_sec;

pub(super) fn validate(args: &Args) -> Result<()> {
    if args.generation_mode.unwrap_or(Mode::Ar) == Mode::Ar {
        ensure!(
            args.diffusion_block_length.is_none(),
            "--diffusion-block-length requires a MIR block mode"
        );
    } else {
        ensure!(args.image.is_empty(), "MIR supports text only");
        ensure!(
            args.temperature == 0.0,
            "MIR block modes require greedy sampling"
        );
        ensure!(
            args.turbo.cache_type_k.is_none()
                && args.turbo.cache_type_v.is_none()
                && args.turbo.kv_cache_mode.is_none(),
            "MIR block modes use the model's own cache"
        );
    }
    Ok(())
}

// Self-speculation starts with the causal argmax computed during prefill.
// Diffusion discards that argmax and denoises every output token.
fn window_tokens(mode: Mode, generated: usize) -> usize {
    match mode {
        Mode::Diffusion => generated,
        Mode::LinearSpeculative | Mode::Ar => generated.saturating_sub(1),
    }
}

pub(super) fn run(
    model: &LoadedModel,
    args: &Args,
    prompt: &[i32],
    max_new_tokens: usize,
    measured: bool,
) -> Result<(mlxcel::GenerationStats, phase_marks::Stamp)> {
    let LoadedModel::DeepSeekV4(model) = model else {
        anyhow::bail!("the requested block mode requires a MIR checkpoint");
    };
    let mode = args.generation_mode.expect("MIR block mode");
    let options = MirGenerateOptions {
        max_new_tokens,
        block_length: args
            .diffusion_block_length
            .unwrap_or_else(|| default_block_length(mode, model.is_quantized())),
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model),
        ignore_eos: args.ignore_eos,
        ..Default::default()
    };
    let mut ids = Vec::with_capacity(max_new_tokens.min(4096));
    let stats = model
        .generate_mir(
            prompt,
            mode,
            &options,
            &mut |id| {
                ids.push(id);
                true
            },
            None,
        )
        .map_err(|err| anyhow!("MIR generation failed: {err}"))?;
    let end = phase_marks::Stamp::now();
    if measured {
        super::print_ids(&ids);
        println!("  Block length: {}", options.block_length);
        println!("  Tokens per pass: {:.2}", stats.tokens_per_pass());
        println!(
            "  Canvas passes: {}, causal passes: {}",
            stats.canvas_passes, stats.causal_passes
        );
    }
    let decode_time_ms = stats.generation_time_s * 1000.0;
    Ok((
        mlxcel::GenerationStats {
            prompt_tokens: stats.prompt_tokens,
            generated_tokens: stats.generated_tokens,
            prefill_time_ms: stats.prompt_time_s * 1000.0,
            prefill_tok_per_sec: stats.prompt_tps(),
            decode_time_ms,
            decode_tok_per_sec: decode_tok_per_sec(
                window_tokens(mode, stats.generated_tokens),
                decode_time_ms,
            ),
        },
        end,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn counts_only_tokens_produced_after_prefill() {
        assert_eq!(window_tokens(Mode::LinearSpeculative, 384), 383);
        assert_eq!(window_tokens(Mode::LinearSpeculative, 0), 0);
        assert_eq!(window_tokens(Mode::Diffusion, 384), 384);
    }

    #[test]
    fn block_arguments_require_greedy_block_mode() {
        let args = |mode: &str, temp: &str| {
            Args::try_parse_from([
                "bench",
                "-m",
                "model",
                "-p",
                "text",
                "--generation-mode",
                mode,
                "--diffusion-block-length",
                "16",
                "--temperature",
                temp,
            ])
            .unwrap()
        };
        assert!(validate(&args("ar", "0")).is_err());
        assert!(validate(&args("diffusion", "0.5")).is_err());
        assert!(validate(&args("linear_speculative", "0")).is_ok());
    }
}
