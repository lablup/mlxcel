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

//! Unit tests for the model-free pieces of the DiffusionGemma serving loop:
//! the server -> engine options mapping, audio/video rejection, sampler
//! parsing, and finish-reason mapping.

use super::*;
use crate::models::diffusion_gemma::{DiffusionFinishReason, DiffusionSamplerKind};

fn defaults() -> DiffusionServeDefaults {
    DiffusionServeDefaults {
        sampler: DiffusionSamplerKind::ConfidenceThreshold,
        confidence_threshold: 0.75,
        max_denoising_steps: Some(24),
        diffusing_interval: 1,
    }
}

#[test]
fn build_diffusion_options_maps_core_fields_and_serve_defaults() {
    let opts = build_diffusion_options(128, 0.7, &[], &defaults(), &[]);
    assert_eq!(opts.max_new_tokens, 128);
    assert_eq!(opts.temperature, 0.7);
    assert_eq!(opts.sampler, DiffusionSamplerKind::ConfidenceThreshold);
    assert_eq!(opts.confidence_threshold, 0.75);
    assert_eq!(opts.max_denoising_steps, Some(24));
    // Canvas knobs keep their engine defaults (not exposed at serve level).
    assert_eq!(opts.min_canvas_length, 64);
    assert_eq!(opts.max_canvas_length, None);
    assert!(!opts.full_canvas);
    assert_eq!(opts.prefill_chunk_size, 512);
}

#[test]
fn build_diffusion_options_unions_stop_tokens_and_config_eos_dedup() {
    // Request stop tokens come first, then config EOS, with duplicates removed
    // while preserving first-seen order.
    let opts = build_diffusion_options(64, 0.0, &[7, 50], &defaults(), &[1, 50, 106]);
    assert_eq!(opts.extra_eos_token_ids, vec![7, 50, 1, 106]);
}

#[test]
fn build_diffusion_options_defaults_apply_with_empty_eos() {
    let opts = build_diffusion_options(32, 0.0, &[], &DiffusionServeDefaults::default(), &[]);
    assert!(opts.extra_eos_token_ids.is_empty());
    assert_eq!(opts.sampler, DiffusionSamplerKind::EntropyBound);
    assert_eq!(opts.confidence_threshold, 0.9);
    assert_eq!(opts.max_denoising_steps, None);
}

#[test]
fn reject_audio_video_flags_unsupported_modalities() {
    assert_eq!(reject_audio_video(false, false), None);
    assert_eq!(
        reject_audio_video(true, false),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
    assert_eq!(
        reject_audio_video(false, true),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
    assert_eq!(
        reject_audio_video(true, true),
        Some(AUDIO_VIDEO_UNSUPPORTED_MSG)
    );
}

#[test]
fn parse_diffusion_sampler_accepts_known_samplers() {
    assert_eq!(
        parse_diffusion_sampler("entropy-bound"),
        Ok(DiffusionSamplerKind::EntropyBound)
    );
    assert_eq!(
        parse_diffusion_sampler("confidence-threshold"),
        Ok(DiffusionSamplerKind::ConfidenceThreshold)
    );
    assert!(parse_diffusion_sampler("nonsense").is_err());
}

#[test]
fn finish_reason_maps_to_server_strings() {
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Length),
        "length"
    );
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Stop),
        "stop"
    );
    // An aborted (client-cancelled) run has no distinct server reason string;
    // it maps to "stop".
    assert_eq!(
        diffusion_finish_reason_str(DiffusionFinishReason::Aborted),
        "stop"
    );
}

#[test]
fn diffusion_serve_defaults_default_is_entropy_bound() {
    let d = DiffusionServeDefaults::default();
    assert_eq!(d.sampler, DiffusionSamplerKind::EntropyBound);
    assert_eq!(d.confidence_threshold, 0.9);
    assert_eq!(d.max_denoising_steps, None);
    assert_eq!(d.diffusing_interval, 1);
}

#[test]
fn diffusion_usage_counts_the_engine_prompt_slice_after_image_expansion() {
    let expanded_prompt = [1, 2, 32000, 32001, 3, 4];
    assert_eq!(
        prompt_tokens_for_usage(&expanded_prompt),
        expanded_prompt.len()
    );
}

// -------------------------------------------------------------------------
// LLaDA-2 MoE serving (issue #546)
// -------------------------------------------------------------------------

#[test]
fn build_llada2_options_maps_core_fields_and_step_override() {
    let opts = build_llada2_options(128, 0.7, 40, 0.9, &[], Some(24), &[]);
    assert_eq!(opts.max_new_tokens, 128);
    assert_eq!(opts.temperature, 0.7);
    assert_eq!(opts.top_k, 40);
    assert_eq!(opts.top_p, 0.9);
    assert_eq!(
        opts.steps, 24,
        "--max-denoising-steps overrides the step count"
    );
    assert!(opts.extra_eos_token_ids.is_empty());
}

#[test]
fn build_llada2_options_unions_stop_tokens_and_config_eos_dedup() {
    // Request stop ids and generation_config EOS ids union with de-duplication.
    let opts = build_llada2_options(64, 0.0, 0, 1.0, &[7, 50], None, &[1, 50, 106]);
    assert_eq!(opts.extra_eos_token_ids, vec![7, 50, 1, 106]);
    // No override -> the engine default step count.
    assert_eq!(opts.steps, Llada2GenerateOptions::default().steps);
}

#[test]
fn reject_llada2_media_rejects_any_modality() {
    assert_eq!(reject_llada2_media(false, false, false), None);
    assert!(
        reject_llada2_media(true, false, false).is_some(),
        "image rejected"
    );
    assert!(
        reject_llada2_media(false, true, false).is_some(),
        "audio rejected"
    );
    assert!(
        reject_llada2_media(false, false, true).is_some(),
        "video rejected"
    );
}

#[test]
fn llada2_usage_count_is_text_prompt_only_because_media_is_rejected() {
    assert_eq!(
        reject_llada2_media(true, false, false),
        Some(LLADA2_MEDIA_UNSUPPORTED_MSG)
    );
    let text_prompt = [1, 2, 3, 4];
    assert_eq!(prompt_tokens_for_usage(&text_prompt), text_prompt.len());
}

#[test]
fn llada2_finish_reason_maps_to_server_strings() {
    assert_eq!(
        llada2_finish_reason_str(Llada2FinishReason::Length),
        "length"
    );
    assert_eq!(llada2_finish_reason_str(Llada2FinishReason::Stop), "stop");
    // An aborted (client-cancelled) run maps to "stop".
    assert_eq!(
        llada2_finish_reason_str(Llada2FinishReason::Aborted),
        "stop"
    );
}

#[test]
fn diffusion_request_controls_reach_both_completion_endpoints() {
    use crate::server::routes::chat::build_generate_options_with_live;
    use crate::server::types::{ChatCompletionRequest, CompletionRequest};
    use serde_json::json;

    let mut body = json!({
        "model": "diffusiongemma",
        "prompt": "Hello",
        "max_denoising_steps": 15,
        "diffusion_sampler": "entropy-bound",
        "diffusion_threshold": 0.25
    });
    let completion: CompletionRequest = serde_json::from_value(body.clone()).unwrap();
    body["messages"] = json!([{"role":"user","content":"Hello"}]);
    let chat: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
    let config = crate::server::ServerConfig::default();
    for params in [chat.params, completion.params] {
        let options =
            build_generate_options_with_live(&params, &config, &config.live_settings(), false);
        for (server_cap, expected) in [(Some(24), 15), (Some(8), 8), (None, 10)] {
            let mut defaults = defaults();
            defaults.max_denoising_steps = server_cap;
            let engine = diffusion_options_from_server(&options, &defaults, &[], 10);
            assert_eq!(engine.max_denoising_steps, Some(expected));
            assert_eq!(engine.sampler, DiffusionSamplerKind::EntropyBound);
            assert_eq!(engine.confidence_threshold, 0.25);
        }
    }

    for (key, bad) in [
        ("max_denoising_steps", json!(0)),
        ("diffusion_sampler", json!("unknown")),
        ("diffusion_threshold", json!(1.1)),
    ] {
        let mut invalid = body.clone();
        invalid[key] = bad;
        assert!(serde_json::from_value::<ChatCompletionRequest>(invalid.clone()).is_err());
        assert!(serde_json::from_value::<CompletionRequest>(invalid).is_err());
    }
}
